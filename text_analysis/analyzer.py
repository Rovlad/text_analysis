"""Core analysis pipeline.

Wraps the Natasha stack (razdel -> slovnet morph tagger -> slovnet syntax
parser -> slovnet NER -> pymorphy lemmatizer). The result keeps the full
dependency tree (head/relation per token) and named-entity spans so that
higher-level extractors such as :mod:`text_analysis.adjectives` can be built
on top of a single pass over the text.
"""
from __future__ import annotations

import re
import statistics
import threading
from collections import Counter
from dataclasses import dataclass, field, asdict
from typing import Any

from natasha import (
    Doc,
    MorphVocab,
    NewsEmbedding,
    NewsMorphTagger,
    NewsNERTagger,
    NewsSyntaxParser,
)
from natasha.segment import Segmenter, Sent
from razdel import sentenize

from .adjectives import (
    NON_DESCRIPTIVE, EntityAdjectives, Reading, collect_adjectives, map_tokens_to_spans, sort_key,
)
from .predication import Predication, collect_predication

# Universal Dependencies POS tags emitted by slovnet, plus two derived tags for the
# traditional Russian classes that UD folds into VERB/ADJ: PRT (причастие) and
# CONV (деепричастие). Russian labels are used in the UI.
POS_LABELS: dict[str, str] = {
    "NOUN": "существительное",
    "PROPN": "имя собственное",
    "ADJ": "прилагательное",
    "PRT": "причастие",
    "VERB": "глагол",
    "CONV": "деепричастие",
    "AUX": "вспомогательный глагол",
    "ADV": "наречие",
    "PRON": "местоимение",
    "DET": "определитель",
    "NUM": "числительное",
    "ADP": "предлог",
    "CCONJ": "сочинительный союз",
    "SCONJ": "подчинительный союз",
    "PART": "частица",
    "INTJ": "междометие",
    "PUNCT": "пунктуация",
    "SYM": "символ",
    "X": "прочее",
}

# Tags that are not "words" for the purpose of word-level statistics.
NON_WORD_POS = {"PUNCT", "SYM"}

TOP_WORDS_LIMIT = 10
# sentence-length histogram bins (words per sentence): (from, to), the last one is open
LENGTH_BINS = [(1, 5), (6, 10), (11, 15), (16, 20), (21, 25), (26, 30), (31, 40), (41, 50), (51, None)]

SENTENCE_END = ".!?…"
# a line-initial capital followed by lowercase letters, or a one-letter word ("И")
_LINE_START = re.compile(r'^(\s*[«"(\[]*)([А-ЯЁ])([а-яё]+|(?![А-ЯЁа-яё]))')
# pymorphy grammemes marking proper nouns: first name, surname, patronymic, place, organisation
_PROPER_GRAMMEMES = ("Name", "Surn", "Patr", "Geox", "Orgn")
# a proper-noun reading this likely (pymorphy score) makes a word a name for verse
# normalisation: keeps "Вера" (0.30) and "Роман" (0.07), drops "Поле" (0.01)
_PROPER_MIN_SCORE = 0.05
# OpenCorpora parts of speech mapped to the UD tags used for dictionary-based tag
# correction; only these three UD tags are ever corrected.
_UD_FOR_OC = {
    "NOUN": {"NOUN"},
    "ADJF": {"ADJ"}, "ADJS": {"ADJ"}, "COMP": {"ADJ"},
    "VERB": {"VERB"}, "INFN": {"VERB"}, "GRND": {"VERB"},
    "PRTF": {"ADJ", "VERB"}, "PRTS": {"ADJ", "VERB"},   # participles go either way
}
# OpenCorpora verbal parts of speech and the UD VerbForm each stands for
_VERB_FORMS = {"VERB": "Fin", "INFN": "Inf", "GRND": "Conv", "PRTF": "Part", "PRTS": "Part"}
# tags for words with little content that sometimes hide a noun ("тени", "сумерки")
_FUNCTION_POS = {"ADV", "PART", "ADP", "CCONJ", "SCONJ", "X"}
_CORRECTABLE = {"NOUN", "ADJ", "VERB", "PROPN"}
# a number written in digits (1902, 3.14, 10:30, 1/2); "1902-го" or "XX" are not matched
_DIGITS = re.compile(r"^\d+([.,:/]\d+)*$")
_PARAGRAPH_BREAK = re.compile(r"\n[ \t\r]*\n")   # a blank line
_LINE_WORD = re.compile(r"[А-ЯЁа-яёA-Za-z0-9]+")
_LINE_TAIL_CHARS = '»")]\''   # closing quotes and brackets ignored when checking how a line ends

TEXT_FORMS = ("auto", "verse", "prose")
# verse detection thresholds: median words per line and share of lines that do not end a sentence
VERSE_MAX_WORDS_PER_LINE = 9
VERSE_MIN_OPEN_LINES = 0.4
VERSE_MIN_LINES = 3


def _ends_sentence(line: str) -> bool:
    tail = line.rstrip().rstrip(_LINE_TAIL_CHARS)
    return bool(tail) and tail[-1] in SENTENCE_END


def detect_form(text: str) -> str:
    """Tell verse from prose by layout alone: ``"verse"`` when the text has at
    least three non-empty lines, the median line is short (≤ 9 words) and at
    least 40 % of the lines do not end a sentence. Prose paragraphs end in
    ``.!?…``; hard-wrapped prose has long lines; dialogue in short lines ends
    each of them with punctuation. A poem whose every line ends in a period is
    the one case that needs ``form="verse"`` to be forced."""
    lines = [line for line in text.replace("\r", "").split("\n") if line.strip()]
    if len(lines) < VERSE_MIN_LINES:
        return "prose"
    words = statistics.median(len(_LINE_WORD.findall(line)) for line in lines)
    open_lines = sum(not _ends_sentence(line) for line in lines) / len(lines)
    return "verse" if words <= VERSE_MAX_WORDS_PER_LINE and open_lines >= VERSE_MIN_OPEN_LINES else "prose"


class ParagraphSegmenter(Segmenter):
    """razdel sentences, except that a blank line always ends one, so a heading
    without a period («Глава 2»), a stanza or a paragraph is never merged into
    the sentence that follows it. Offsets stay absolute; single line breaks are
    not boundaries (verse sentences span lines)."""

    def sentenize(self, text):
        pos = 0
        for m in [*_PARAGRAPH_BREAK.finditer(text), None]:
            end = m.start() if m else len(text)
            chunk = text[pos:end]
            if chunk.strip():
                for s in sentenize(chunk):
                    yield Sent(pos + s.start, pos + s.stop, s.text)
            pos = m.end() if m else end


@dataclass
class Token:
    id: str            # natasha id, "<sentence>_<index>", e.g. "1_4"
    sent_id: int       # 1-based sentence number
    text: str
    start: int         # character offsets into the original text
    stop: int
    pos: str           # UD tag, e.g. NOUN, or derived PRT / CONV (labels in POS_LABELS)
    lemma: str | None
    ud_pos: str = ""   # the tagger's original UD tag (ADJ or VERB for PRT, VERB for CONV)
    feats: dict[str, str] = field(default_factory=dict)
    head_id: str | None = None   # syntax head token id ("1_0" means root)
    rel: str | None = None       # UD dependency relation, e.g. amod, nsubj
    ner: str | None = None       # PER / LOC / ORG when inside a named-entity span
    line_id: int | None = None   # verse line (see Line); None for prose


@dataclass
class Sentence:
    id: int
    text: str
    start: int
    stop: int
    words: int = 0     # tokens that are not punctuation or symbols


@dataclass
class Line:
    """A verse line. Only produced when the text's form is verse."""
    id: int            # 1-based, counting non-empty lines only
    stanza: int        # 1-based group of lines separated by blank lines
    text: str
    start: int         # character offsets into the original text (a trailing \r is excluded)
    stop: int
    words: int = 0     # tokens that are not punctuation or symbols


@dataclass
class Span:
    """Named-entity span (PER, LOC or ORG) with its normalised form."""
    start: int
    stop: int
    type: str
    text: str
    normal: str | None


@dataclass
class Stats:
    total_tokens: int
    word_tokens: int
    sentences: int
    unique_lemmas: int
    pos_counts: list[dict[str, Any]]   # sorted by count desc
    top_words: list[dict[str, Any]] = field(default_factory=list)  # per word class, see _top_words
    sentence_lengths: dict[str, Any] = field(default_factory=dict)  # see _sentence_lengths
    lines: int = 0     # verse lines and stanzas; 0 for prose
    stanzas: int = 0


_WORD_CLASS_FOR_POS = {
    "NOUN": "noun", "PROPN": "noun",
    "VERB": "verb", "AUX": "verb",
    "ADJ": "adjective",
    "ADV": "adverb",
    "PRT": "participle",
    "CONV": "gerund",
}


def _clip_spans_to_sentences(spans: list[Span], sentences: list[Sentence], text: str) -> list[Span]:
    """The NER tagger sees the whole text, so a span can run across a sentence
    boundary («Глава 2 ⏎⏎ Старый профессор»); cut such spans at the boundary and
    keep the pieces that contain letters (their normal form is the surface text)."""
    out: list[Span] = []
    for span in spans:
        pieces = [s for s in sentences if s.start < span.stop and s.stop > span.start]
        if len(pieces) <= 1:
            out.append(span)
            continue
        for sent in pieces:
            start, stop = max(span.start, sent.start), min(span.stop, sent.stop)
            while start < stop and text[start].isspace():
                start += 1
            while stop > start and text[stop - 1].isspace():
                stop -= 1
            piece = text[start:stop]
            if any(ch.isalpha() for ch in piece):
                out.append(Span(start=start, stop=stop, type=span.type, text=piece, normal=piece))
    return out


def _word_class(token: Token) -> str | None:
    """Traditional Russian word classes used for the frequency lists."""
    return _WORD_CLASS_FOR_POS.get(token.pos)


WORD_CLASS_LABELS = {
    "noun": "существительные",   # including proper nouns (PROPN)
    "verb": "глаголы",
    "adjective": "прилагательные",
    "adverb": "наречия",
    "participle": "причастия",
    "gerund": "деепричастия",
}


@dataclass
class AnalysisResult:
    text: str
    sentences: list[Sentence]
    tokens: list[Token]
    spans: list[Span]
    stats: Stats
    entities: list[EntityAdjectives]   # adjectives grouped by person/object
    form: str = "prose"                # "verse" or "prose" (detected or forced)
    lines: list[Line] = field(default_factory=list)   # verse lines; empty for prose
    predication: Predication | None = None   # stage 3: how the text expresses its predicates

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RussianAnalyzer:
    """Loads the Natasha models once and analyses texts.

    Model loading takes well under a second and ~200 MB of RAM, but it should
    still happen once per process; use :func:`get_analyzer` for a shared
    instance.
    """

    def __init__(self) -> None:
        self.segmenter = ParagraphSegmenter()
        self.morph_vocab = MorphVocab()
        embedding = NewsEmbedding()
        self.morph_tagger = NewsMorphTagger(embedding)
        self.syntax_parser = NewsSyntaxParser(embedding)
        self.ner_tagger = NewsNERTagger(embedding)

    def analyze(
        self,
        text: str,
        normalize_verse: bool = True,
        resolve_pronouns: bool = True,
        form: str = "auto",
    ) -> AnalysisResult:
        """Analyse ``text``.

        ``normalize_verse`` lowercases line-initial capitals that do not start a
        sentence (poetry and song lyrics), which otherwise mislead the
        news-trained parser. Offsets and reported token texts always refer to
        the original text. ``resolve_pronouns`` attributes adjectives of
        "он"/"она"/"они"/"который" to the noun they refer to. ``form`` is
        ``"verse"``, ``"prose"`` or ``"auto"`` (see :func:`detect_form`); verse
        gets :class:`Line` objects and a ``line_id`` on every token.
        """
        if form not in TEXT_FORMS:
            raise ValueError(f"form must be one of {TEXT_FORMS}, got {form!r}")
        if form == "auto":
            form = detect_form(text)
        source = self._normalize_verse_case(text) if normalize_verse else text
        doc = Doc(source)
        doc.segment(self.segmenter)
        doc.tag_morph(self.morph_tagger)
        doc.parse_syntax(self.syntax_parser)
        doc.tag_ner(self.ner_tagger)
        derived_pos: dict[str, str] = {}   # token id -> PRT / CONV where applicable
        whole_spans = {(s.start, s.stop) for s in doc.spans}
        for token in doc.tokens:
            if _DIGITS.match(token.text):
                token.pos = "NUM"   # the news-trained tagger reads "1902" (as in "в 1902 году") as an ordinal ADJ
            self._fix_pos_from_dictionary(token, is_name=(token.start, token.stop) in whole_spans)
            self._fix_verb_form(token)
            token.lemmatize(self.morph_vocab)
            derived = self._derived_pos(token)
            if derived:
                derived_pos[token.id] = derived
            if token.pos == "ADJ" or derived == "PRT":
                token.lemma = self._adjective_lemma(token.text, token.lemma)
        for span in doc.spans:
            span.normalize(self.morph_vocab)

        sentences = [
            Sentence(id=i, text=text[s.start:s.stop], start=s.start, stop=s.stop)
            for i, s in enumerate(doc.sents, start=1)
        ]
        spans = _clip_spans_to_sentences(
            [Span(start=s.start, stop=s.stop, type=s.type, text=text[s.start:s.stop], normal=s.normal)
             for s in doc.spans],
            sentences, text,
        )

        tokens = [
            Token(
                id=t.id,
                sent_id=int(t.id.split("_")[0]),
                text=text[t.start:t.stop],
                start=t.start,
                stop=t.stop,
                pos=derived_pos.get(t.id, t.pos or "X"),
                ud_pos=t.pos or "X",
                lemma=t.lemma,
                feats=dict(t.feats or {}),
                head_id=t.head_id,
                rel=t.rel,
            )
            for t in doc.tokens
        ]
        span_of = map_tokens_to_spans(tokens, spans)
        for t in tokens:
            span = span_of.get(t.id)
            if span is not None:
                t.ner = span.type
        words_per_sentence = Counter(t.sent_id for t in tokens if t.pos not in NON_WORD_POS)
        for sentence in sentences:
            sentence.words = words_per_sentence.get(sentence.id, 0)
        lines = self._lines(text) if form == "verse" else []
        if lines:
            self._map_tokens_to_lines(tokens, lines)
            words_per_line = Counter(t.line_id for t in tokens if t.pos not in NON_WORD_POS)
            for line in lines:
                line.words = words_per_line.get(line.id, 0)
        return AnalysisResult(
            text=text,
            sentences=sentences,
            tokens=tokens,
            spans=spans,
            stats=self._stats(tokens, sentences, lines),
            entities=collect_adjectives(
                tokens, spans, span_of, resolve_pronouns=resolve_pronouns, readings=self._readings,
            ),
            form=form,
            lines=lines,
            predication=collect_predication(
                tokens, sentences, lines, readings=self._readings, is_predicative=self._is_predicative,
            ),
        )

    @staticmethod
    def _lines(text: str) -> list[Line]:
        """Non-empty source lines with absolute offsets; a blank line starts a new stanza."""
        lines: list[Line] = []
        stanza, pos, after_blank = 1, 0, False
        for raw in text.split("\n"):
            content = raw.rstrip("\r")
            if content.strip():
                if after_blank and lines:
                    stanza += 1
                after_blank = False
                lines.append(Line(id=len(lines) + 1, stanza=stanza, text=content, start=pos, stop=pos + len(content)))
            else:
                after_blank = True
            pos += len(raw) + 1
        return lines

    @staticmethod
    def _map_tokens_to_lines(tokens: list[Token], lines: list[Line]) -> None:
        """One forward pass: tokens and lines are both ordered by offset and a
        token never crosses a line break."""
        i = 0
        for t in tokens:
            while i < len(lines) and lines[i].stop <= t.start:
                i += 1
            if i < len(lines) and lines[i].start <= t.start:
                t.line_id = lines[i].id

    def _normalize_verse_case(self, text: str) -> str:
        """Lowercase the first letter of a line when the previous non-empty line
        did not end a sentence and the word is not a proper noun. Only single
        Cyrillic letters change, so character offsets stay identical."""
        lines = text.split("\n")
        prev_ended_sentence = True
        for i, line in enumerate(lines):
            if not line.strip():
                prev_ended_sentence = True   # a blank line ends a stanza, paragraph or heading
                continue
            m = _LINE_START.match(line)
            if m and not prev_ended_sentence and not self._is_proper_noun(m.group(2) + m.group(3)):
                pos = m.end(1)
                lines[i] = line[:pos] + line[pos].lower() + line[pos + 1:]
            prev_ended_sentence = _ends_sentence(line)
        return "\n".join(lines)

    def _is_proper_noun(self, word: str) -> bool:
        """A word with a plausible proper-noun reading. Names that are also common
        words ("Вера", "Роман", "Волков") count; a marginal name reading of an
        ordinary word ("Поле", "Свет") does not."""
        if not self.morph_vocab.word_is_known(word.lower()):
            return True  # unknown to the dictionary: most likely a name, keep the capital
        return any(
            form.score >= _PROPER_MIN_SCORE and any(g in str(form.tag) for g in _PROPER_GRAMMEMES)
            for form in self.morph_vocab.parse(word)
        )

    def _fix_pos_from_dictionary(self, token, is_name: bool = False) -> None:
        """The news-trained tagger sometimes mislabels a rare or ambiguous word
        ("кильватерной" -> VERB, "синее" -> NOUN, "нож" -> ADJ). When the
        dictionary knows the word and every reading agrees on a different part
        of speech among NOUN/ADJ/VERB, trust the dictionary. Words with mixed
        readings ("стекло", "печь") are left to the tagger.

        A capitalised adjective next to a name ("Усталый Петров") is often
        tagged PROPN; it becomes ADJ when the dictionary knows it only as an
        adjective and it is not a whole named-entity span (``is_name``). The
        same goes for a line-initial imperative in verse ("Войди на закате")
        that the dictionary knows only as a verb."""
        if token.pos not in _CORRECTABLE or not self.morph_vocab.word_is_known(token.text.lower()):
            return
        forms = self.morph_vocab.parse(token.text)
        allowed: set[str] = set()
        for form in forms:
            tags = _UD_FOR_OC.get(form.tag.POS)
            if tags is None:
                return  # a reading outside NOUN/ADJ/VERB: not our call
            allowed |= tags
        if token.pos == "PROPN":   # features are kept: a name's case is usually right
            if (allowed in ({"ADJ"}, {"VERB"}) and not is_name
                    and not any(g in str(f.tag) for f in forms for g in _PROPER_GRAMMEMES)):
                (token.pos,) = allowed
            return
        if token.pos == "ADJ" and all(f.tag.POS == "ADJS" for f in forms):
            if (token.feats or {}).get("Variant") != "Short":
                self._take_reading(token, forms)   # «бледен» with the features of a full form
            return
        if token.pos in allowed or len(allowed) != 1:
            return
        self._take_reading(token, forms)

    def _fix_verb_form(self, token) -> None:
        """Correct the verb form the tagger guessed when the dictionary leaves no
        choice: "дрожа" tagged finite is a gerund, "потревожу" tagged as a gerund
        is finite, "бы" or "угрюмо" tagged as a verb is not one, and "грохочет"
        tagged as an adverb is. Features are taken from the dictionary reading.
        Words the dictionary does not know, or knows under several verb forms,
        are left to the tagger; so are nouns and names (see
        :meth:`_fix_pos_from_dictionary`)."""
        if not self.morph_vocab.word_is_known(token.text.lower()):
            return
        forms = self.morph_vocab.parse(token.text)
        verbal = [f for f in forms if f.tag.POS in _VERB_FORMS]
        if token.pos in ("VERB", "AUX"):
            if verbal:
                if len({_VERB_FORMS[f.tag.POS] for f in verbal}) > 1:
                    return
                if (token.feats or {}).get("VerbForm") != _VERB_FORMS[verbal[0].tag.POS]:
                    self._take_reading(token, verbal)
            elif not any(f.tag.POS == "PRED" for f in forms):   # "нет" stays a (state) verb
                # an adverb reading wins over a short adjective: "угрюмо", "вечно"
                self._take_reading(token, [f for f in forms if f.tag.POS in ("PRCL", "ADVB")] or forms)
        elif token.pos not in ("NOUN", "PROPN") and all(f.tag.POS == "VERB" for f in forms):
            self._take_reading(token, forms)
        elif token.pos in _FUNCTION_POS and all(f.tag.POS == "NOUN" for f in forms):
            self._take_reading(token, forms)   # "тени" tagged as a particle

    @staticmethod
    def _take_reading(token, forms: list) -> None:
        """Give the token the part of speech and features of a dictionary reading:
        the one sharing most features with the tagger's guess, else the likeliest."""
        old = (token.feats or {}).items()
        best = max(forms, key=lambda f: (len(old & f.feats.items()), f.score))
        token.pos, token.feats = best.pos, dict(best.feats)
        if token.feats.get("Variant") == "Brev":
            token.feats["Variant"] = "Short"   # the tagger's name for short forms

    def _readings(self, token: Token) -> set[Reading]:
        """(case, number, gender) of every dictionary reading that fits the part of
        speech of an adjective, participle, noun or pronoun; empty if unknown."""
        wanted = ("ADJF", "ADJS", "PRTF", "PRTS") if token.pos in ("ADJ", "PRT") else ("NOUN", "NPRO")
        if not self.morph_vocab.word_is_known(token.text.lower()):
            return set()
        return {
            (f.feats.get("Case"), f.feats.get("Number"), f.feats.get("Gender"))
            for f in self.morph_vocab.parse(token.text) if f.tag.POS in wanted
        }

    def _is_predicative(self, token: Token) -> bool:
        """An impersonal predicate in the dictionary: "надо", "пора", "тепло"."""
        return any(f.tag.POS == "PRED" or "Prdx" in str(f.tag)
                   for f in self.morph_vocab.parse(token.text)) and token.text.lower() != "здесь"

    def _derived_pos(self, token) -> str | None:
        """PRT for participles and CONV for gerunds, which Universal Dependencies
        tags as VERB (with VerbForm=Part/Conv) or, for attributive participles
        such as "потрёпанную", as plain ADJ; the latter are recognised through
        the dictionary."""
        verb_form = (token.feats or {}).get("VerbForm")
        if token.pos in ("VERB", "AUX"):
            if verb_form == "Conv":
                return "CONV"
            if verb_form == "Part":
                return "PRT"
        elif token.pos == "ADJ" and self._participle_form(token.text, token.lemma) is not None:
            return "PRT"
        return None

    def _participle_form(self, word: str, lemma: str | None):
        """The dictionary reading under which ``word`` is a participle with the
        given lemma, or None."""
        for form in self.morph_vocab.parse(word):
            if form.tag.POS in ("PRTF", "PRTS") and form.normal == lemma:
                return form
        return None

    def _adjective_lemma(self, word: str, lemma: str | None) -> str | None:
        """Participles used as adjectives ("потрёпанную") get the infinitive as
        their pymorphy normal form; return the masculine nominative singular
        participle ("потрёпанный") instead, so it reads as an adjective."""
        form = self._participle_form(word, lemma)
        if form is None:
            return lemma
        inflected = form.inflect({"Nom", "Sing", "Masc"})
        return inflected.word if inflected else lemma

    def _stats(self, tokens: list[Token], sentences: list[Sentence], lines: list[Line] = ()) -> Stats:
        counts = Counter(t.pos for t in tokens)
        word_tokens = [t for t in tokens if t.pos not in NON_WORD_POS]
        n_words = len(word_tokens)
        pos_counts = [
            {
                "pos": pos,
                "label": POS_LABELS.get(pos, pos),
                "count": n,
                # share among word tokens; punctuation gets a share of the total instead
                "share": round(
                    100 * n / (n_words if pos not in NON_WORD_POS and n_words else len(tokens) or 1),
                    1,
                ),
            }
            for pos, n in counts.most_common()
        ]
        return Stats(
            total_tokens=len(tokens),
            word_tokens=n_words,
            sentences=len(sentences),
            unique_lemmas=len({(t.lemma or t.text).lower() for t in word_tokens}),
            pos_counts=pos_counts,
            top_words=self._top_words(tokens),
            sentence_lengths=self._sentence_lengths(sentences),
            lines=len(lines),
            stanzas=max((line.stanza for line in lines), default=0),
        )

    @staticmethod
    def _sentence_lengths(sentences: list[Sentence]) -> dict[str, Any]:
        """Distribution of sentence length in words: summary numbers, a count per
        exact length and a histogram over LENGTH_BINS (trailing empty bins dropped).
        Sentences without a single word (a lone «…») are left out."""
        lengths = sorted(s.words for s in sentences if s.words > 0)
        if not lengths:
            return {"count": 0, "min": 0, "max": 0, "mean": 0, "median": 0, "lengths": [], "histogram": []}
        n = len(lengths)
        histogram = []
        for lo, hi in LENGTH_BINS:
            count = sum(1 for x in lengths if x >= lo and (hi is None or x <= hi))
            histogram.append({
                "from": lo, "to": hi, "label": f"{lo}–{hi}" if hi else f"{lo}+",
                "count": count, "share": round(100 * count / n, 1),
            })
        while len(histogram) > 1 and histogram[-1]["count"] == 0:
            histogram.pop()
        return {
            "count": n,
            "min": lengths[0],
            "max": lengths[-1],
            "mean": round(statistics.fmean(lengths), 1),
            "median": statistics.median(lengths),
            "lengths": [{"words": w, "count": c} for w, c in sorted(Counter(lengths).items())],
            "histogram": histogram,
        }

    def _top_words(self, tokens: list[Token], limit: int = TOP_WORDS_LIMIT) -> list[dict[str, Any]]:
        """The most frequent words of each class, counted by lowercased lemma
        (gerunds by their own form, since their lemma is the infinitive).
        A word is shown capitalised when every occurrence was tagged as a
        proper noun and the dictionary knows it as a name ("Петров"), so a
        sentence-initial "Кот" still merges with "кот". Pronominal adjectives
        ("сам", "такой", "весь") are not listed among adjectives."""
        counters: dict[str, Counter] = {key: Counter() for key in WORD_CLASS_LABELS}
        common: set[str] = set()   # words seen at least once as a common noun
        for t in tokens:
            cls = _word_class(t)
            if cls is None:
                continue
            word = (t.text if cls == "gerund" else (t.lemma or t.text)).lower()
            if cls == "adjective" and word in NON_DESCRIPTIVE:
                continue
            counters[cls][word] += 1
            if t.pos != "PROPN":
                common.add(word)

        def display(word: str) -> str:
            if word not in common and self._is_proper_noun(word):
                return word.capitalize()
            return word

        return [
            {
                "key": key,
                "label": WORD_CLASS_LABELS[key],
                "total": sum(counter.values()),
                "words": [
                    {"word": display(w), "count": n}
                    for w, n in sorted(counter.items(), key=lambda kv: (-kv[1], sort_key(kv[0])))[:limit]
                ],
            }
            for key, counter in counters.items()
        ]


_analyzer: RussianAnalyzer | None = None
_lock = threading.Lock()


def get_analyzer() -> RussianAnalyzer:
    """Return the process-wide analyzer, loading models on first use."""
    global _analyzer
    if _analyzer is None:
        with _lock:
            if _analyzer is None:
                _analyzer = RussianAnalyzer()
    return _analyzer
