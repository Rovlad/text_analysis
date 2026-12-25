"""Stage 3: the predication profile of a text («событийность»).

Where does the text put its events? Every token that can carry a predicate is
classified by the grammatical means it uses (a finite verb, a non-finite form,
a nominal predicate with or without a copula, a bare nominative), deverbal
nouns are counted as nominalised events, and finite verbs are sorted into
action / state / perception by lemma. For verse the same is reported per line
(lines without a finite verb and the longest run of them), for prose per
sentence. The measures follow the corpus study of Balmont's «Безглагольность»
this stage grew out of, so the numbers stay comparable with it.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Iterator

from .adjectives import SUBJECT_RELS, Reading, sort_key

if TYPE_CHECKING:  # avoid a circular import at runtime
    from .analyzer import Line, Sentence, Token

NON_WORD_POS = {"PUNCT", "SYM"}
VERB_POS = {"VERB", "AUX", "PRT", "CONV"}
# parts of speech that can head a clause without a verb («профессор был усталым», «я — один»)
NOMINAL_POS = {"NOUN", "PROPN", "ADJ", "ADV", "PRON", "DET", "NUM"}

KIND_LABELS = {
    "finite": "личный глагол",
    "infinitive": "инфинитив",
    "participle": "причастие",
    "gerund": "деепричастие",
    "nominal": "именное сказуемое",
    "nominative": "назывное",
}
# punctuation that separates a predicate from a verb it has nothing to do with; nominal
# predicates are looked for within a clause, bare nominatives within a larger segment
CLAUSE_BREAK = set(",;:.!?…–—-")
SEGMENT_BREAK = CLAUSE_BREAK - {","}
PREPOSITION_OBJECTS = {"всём", "всем"}   # «Во всём утомленье»: the pronoun is the object
NON_FINITE_KINDS = ("infinitive", "participle", "gerund")

VERB_CLASS_LABELS = {"action": "действие", "state": "состояние", "perception": "восприятие"}
# lemma lists; every other verb counts as action
STATE_VERBS = {
    "быть", "бывать", "стать", "становиться", "остаться", "оставаться", "являться",
    "жить", "существовать", "лежать", "стоять", "сидеть", "висеть", "спать", "дремать", "молчать",
    "грустить", "тосковать", "скучать", "радоваться", "страдать", "болеть", "любить", "ненавидеть",
    "хотеть", "желать", "помнить", "знать", "верить", "надеяться", "бояться", "мочь", "уметь",
    "нет",
}
PERCEPTION_VERBS = {
    "видеть", "увидеть", "видать", "смотреть", "посмотреть", "глядеть", "поглядеть", "взглянуть",
    "слышать", "услышать", "слушать", "послушать", "слышаться", "чувствовать", "почувствовать",
    "ощущать", "ощутить", "замечать", "заметить", "наблюдать", "казаться", "показаться",
    "мерещиться", "чудиться", "сниться", "пахнуть", "веять", "звучать", "звенеть", "блестеть",
    "блистать", "сиять", "сверкать", "мерцать", "светиться", "темнеть", "белеть", "чернеть",
    "синеть", "зеленеть", "краснеть", "желтеть",
}

# deverbal nouns («колыханье», «молчание», «прикосновение», «забытьё»); -ость/-ство/-ота are
# left out on purpose: they mostly name qualities («усталость»), not events
NOMINALIZATION_SUFFIXES = ("ание", "ение", "яние", "ние", "анье", "енье", "янье", "нье", "тие", "тье")
NOMINALIZATION_MIN_LENGTH = 5
# (lemmas as pymorphy gives them: «счастие», no ё)
NOT_NOMINALIZATIONS = {"платье", "счастье", "счастие", "здание", "мнение", "имение", "ущелье", "поместье",
                       "братья", "варенье", "печенье", "затишье", "побережье", "предместье", "раздолье"}


@dataclass
class PredicateMention:
    token_id: str
    text: str
    lemma: str | None
    kind: str            # a key of KIND_LABELS
    verb_class: str | None   # action / state / perception for finite verbs, else None
    sent_id: int
    line_id: int | None
    start: int
    stop: int


@dataclass
class UnitPredication:
    """Predicates in one verse line or one sentence."""
    id: int
    words: int
    finite: int
    nonfinite: int
    nominal: int         # nominal predicates and bare nominatives
    verb_free: bool      # has words but no finite verb


@dataclass
class Predication:
    words: int
    kinds: list[dict[str, Any]]           # [{kind, label, count, share}] share = % of word tokens
    nominalizations: int
    densities: dict[str, float]           # per 100 word tokens, see _densities
    verb_classes: list[dict[str, Any]]    # [{key, label, count, share, words}] over finite verbs
    sentences: list[UnitPredication]
    lines: list[UnitPredication] = field(default_factory=list)   # verse only
    verb_free_sentences: int = 0
    verb_free_lines: int = 0
    verb_free_line_ratio: float | None = None
    longest_verb_free_run: int = 0        # consecutive verse lines without a finite verb
    mentions: list[PredicateMention] = field(default_factory=list)
    nominalization_words: list[dict[str, Any]] = field(default_factory=list)   # [{word, count}]


def is_nominalization(token: Token) -> bool:
    lemma = (token.lemma or token.text).lower().replace("ё", "е")
    return (
        token.pos == "NOUN"
        and len(lemma) >= NOMINALIZATION_MIN_LENGTH
        and lemma.endswith(NOMINALIZATION_SUFFIXES)
        and lemma not in NOT_NOMINALIZATIONS
    )


def verb_class(token: Token) -> str:
    lemma = (token.lemma or token.text).lower()
    if lemma in PERCEPTION_VERBS:
        return "perception"
    if lemma in STATE_VERBS:
        return "state"
    return "action"


def _is_finite(token: Token) -> bool:
    """A VERB/AUX that is not an infinitive. Participles and gerunds carry
    their own tags, and a verb retagged from the dictionary («Чернеет» with
    adjective features, «Войди» tagged as a name) has no VerbForm at all."""
    return token.pos in ("VERB", "AUX") and token.feats.get("VerbForm", "Fin") == "Fin"


def _verbal_kind(token: Token) -> str | None:
    if token.pos == "PRT":
        return "participle"
    if token.pos == "CONV":
        return "gerund"
    if _is_finite(token):
        return "finite"
    if token.pos in ("VERB", "AUX") and token.feats.get("VerbForm") == "Inf":
        return "infinitive"
    return None


class _NominalPredicates:
    """Finds the predicates of verbless clauses in one sentence.

    The parser is least reliable exactly here (with no verb to hold on to it
    picks almost any word as the root), so its links only propose candidates;
    word order, prepositions and dictionary cases decide.
    """

    def __init__(self, tokens: list[Token], children: dict[str, list[Token]],
                 readings: Callable[[Token], set[Reading]] | None,
                 is_predicative: Callable[[Token], bool] | None):
        self.tokens = tokens
        self.children = children
        self.by_id = {t.id: t for t in tokens}
        self.position = {t.id: i for i, t in enumerate(tokens)}
        self.readings = readings
        self.is_predicative = is_predicative
        self.clause = self._split(CLAUSE_BREAK, conjunctions=True)
        self.segment = self._split(SEGMENT_BREAK)
        # clauses with a verb of their own; a copula leaves room for a nominal predicate
        self.verbal_clauses = {self.clause[t.id] for t in tokens if self._full_verb(t)}
        self.verbal_segments = {self.segment[t.id] for t in tokens
                                if _is_finite(t) or self._full_verb(t) or t.pos == "CONV"}

    def _split(self, breaks: set[str], conjunctions: bool = False) -> dict[str, int]:
        """Token id -> number of the stretch between separators it belongs to."""
        out, n = {}, 0
        for t in self.tokens:
            if (t.pos == "PUNCT" and set(t.text) & breaks) or (conjunctions and t.pos == "CCONJ"):
                n += 1
            out[t.id] = n
        return out

    @staticmethod
    def _full_verb(t: Token) -> bool:
        if t.pos == "PRT":
            return t.feats.get("Variant") == "Short"   # «на нас наложен гнет»
        return _is_finite(t) and (t.lemma or "") not in ("быть", "нет")

    def _cases(self, t: Token) -> set[str | None]:
        cases = {case for case, _, _ in self.readings(t)} if self.readings else set()
        return cases or {t.feats.get("Case")}

    def _preposition(self, t: Token) -> bool:
        """Is the word governed by a preposition, whatever the parser made of it?"""
        return self._preposition_of(t) is not None

    def _preposition_of(self, t: Token) -> str | None:
        for prev in reversed(self.tokens[:self.position[t.id]]):
            if prev.pos == "ADP":
                return prev.text.lower()
            if prev.pos not in ("ADJ", "PRT", "DET", "NUM"):
                return None
            if prev.text.lower() in PREPOSITION_OBJECTS and "Nom" in self._cases(t):
                return None   # «Во всём утомленье»: «всём» stands for a noun itself
        return None

    def _attribute(self, t: Token) -> bool:
        """A possessive right after its noun: «голос мой», «лицо мое»."""
        i = self.position[t.id]
        return t.pos == "DET" and i > 0 and self.tokens[i - 1].pos == "NOUN"

    def _joined(self, a: Token, b: Token) -> bool:
        """Two nouns with nothing but "и" and modifiers between them."""
        i, j = sorted((self.position[a.id], self.position[b.id]))
        between = [t.pos for t in self.tokens[i + 1:j]]
        return (a.pos == b.pos == "NOUN" and "CCONJ" in between
                and set(between) <= {"CCONJ", "ADJ", "PRT", "DET"})

    def find(self) -> dict[str, str]:
        """Token id -> "nominal" or "nominative"."""
        nominal = {t.id for t in self.tokens if self._is_nominal(t)}
        with_nominal = {self.segment[id_] for id_ in nominal}
        subjects: set[int] = set()   # segments that hold the subject of a predicate after a dash
        for t in self._dash_predicates():
            before = self.segment[t.id] - 1
            if not with_nominal & {before, self.segment[t.id]}:
                nominal.add(t.id)
                subjects.add(before)
        # coordinated predicates count one by one, as verbs do: «Одежды бедны и грубы»
        for t in self.tokens:
            head = self.by_id.get(t.head_id)
            if (t.rel == "conj" and head is not None and head.id in nominal and head.pos in ("ADJ", "ADV")
                    and t.pos == head.pos and t.feats.get("Degree") == head.feats.get("Degree")
                    and self.clause[t.id] not in self.verbal_clauses):
                nominal.add(t.id)
        kinds = {id_: "nominal" for id_ in nominal}
        taken = {self.segment[id_] for id_ in nominal} | subjects | self.verbal_segments
        for t in self.tokens:   # one bare nominative per segment, the first
            if self.segment[t.id] not in taken and self._is_nominative(t, nominal):
                taken.add(self.segment[t.id])
                kinds[t.id] = "nominative"
        return kinds

    def _is_nominal(self, t: Token) -> bool:
        if t.pos not in NOMINAL_POS or t.rel in SUBJECT_RELS and t.feats.get("Variant") != "Short":
            return False   # a subject is never the predicate, whatever the parser hangs under it
        rels = {c.rel for c in self.children.get(t.id, ())}
        copula = "cop" in rels
        if not copula and self.clause[t.id] in self.verbal_clauses:
            return False   # «Руль дощатый сдвинул»: the verb is the predicate
        if t.feats.get("Variant") == "Short" and t.feats.get("Gender") != "Neut":
            return True    # these forms have no other use: «Как бледен месяц»
        if self._impersonal(t):
            return True
        if self._attribute(t):
            return False
        subjects = [c for c in self.children.get(t.id, ()) if c.rel in SUBJECT_RELS]
        if self._preposition(t):
            # «муж был в связи», «Жизнь — без начала», but «У меня — ручки», «ручки у меня»
            # are about the noun
            return copula or self._preposition_of(t) != "у" and any(self.position[c.id] < self.position[t.id] for c in subjects)
        if not copula and any(self._joined(c, t) for c in subjects):
            return False   # «Песни и тревога на пустой реке»
        if not copula and not subjects:
            return t.rel == "root" and t.feats.get("Variant") == "Short"   # «Мне холодно»
        if t.pos == "ADV" or t.feats.get("Variant") == "Short" or t.feats.get("Degree") == "Cmp":
            return True
        cases = self._cases(t)
        return bool(cases & {"Nom", None}) or (copula and "Ins" in cases)

    def _impersonal(self, t: Token) -> bool:
        """«Тепло и темно», «Не надо свечки», «Пора забыться»: a word the dictionary
        knows as a predicative, in a sentence without a verb or with an infinitive."""
        if self.is_predicative is None or t.pos not in ("ADV", "ADJ", "NOUN") or not self.is_predicative(t):
            return False
        if t.pos == "NOUN":
            following = self.tokens[self.position[t.id] + 1:][:1]
            return any(_verbal_kind(n) == "infinitive" for n in following)
        return not any(self._full_verb(o) or o.pos == "CONV" for o in self.tokens)

    def _false_nominative(self, t: Token) -> bool:
        """A genitive or dative that coincides with a nominative form: «3 марта»,
        «Моей матери», «на завесе окна», «Марии Павловне» (as a plural)."""
        if t.pos == "PROPN" and self.readings:
            readings = self.readings(t)
            plural_only = not any(case == "Nom" and number != "Plur" for case, number, _ in readings)
            # A name with singular forms is hardly ever meant in the plural, so the tagger must
            # say so («Афины», also a genitive of «Афина»); «Карпаты» has no singular at all, and
            # a name the dictionary does not know («Зурбаган») has only the tagger's case.
            if (plural_only and any(number == "Sing" for _, number, _ in readings)
                    and t.feats.get("Case") != "Nom"):
                return True
        prev = self.tokens[self.position[t.id] - 1] if self.position[t.id] else None
        if prev is None or prev.text.lower() in PREPOSITION_OBJECTS:
            return False
        if prev.pos in ("ADJ", "PRT", "DET"):
            return not self._cases(prev) & {"Nom", None}
        return prev.text.isdigit() or prev.pos in ("NOUN", "PROPN") and "Gen" in self._cases(t)

    def _dash_predicates(self) -> Iterator[Token]:
        """«Россия – Сфинкс», «Это небо – твое»: a nominative subject, a dash and a
        nominative predicate, whichever of them the parser took for the root."""
        for i, dash in enumerate(self.tokens):
            if dash.text not in ("–", "—", "-") or not 0 < i < len(self.tokens) - 1:
                continue
            before, after = self.segment[self.tokens[i - 1].id], self.segment[self.tokens[i + 1].id]
            if before in self.verbal_segments or after in self.verbal_segments:
                continue
            left = [t for t in self.tokens[:i] if self.segment[t.id] == before]
            if any(t.pos in ("ADP", "PUNCT") for t in left) or not any(
                    t.pos in ("NOUN", "PROPN", "PRON") and "Nom" in self._cases(t) for t in left):
                continue   # «За плечами – ружьеца» has no subject before the dash
            modifier = None
            for t in self.tokens[i + 1:]:
                if t.pos in ("NOUN", "PROPN"):
                    if "Nom" in self._cases(t):
                        yield t
                    break
                if t.pos in ("ADJ", "DET", "NUM") and "Nom" in self._cases(t):
                    modifier = modifier or t
                elif t.pos not in ("PART", "ADV", "CCONJ"):
                    if modifier is not None:
                        yield modifier   # the predicate is the adjective itself
                    break

    def _is_nominative(self, t: Token, nominal: set[str]) -> bool:
        if t.pos not in ("NOUN", "PROPN") or self._preposition(t) or "Nom" not in self._cases(t):
            return False
        if self._false_nominative(t):
            return False
        head = self.by_id.get(t.head_id)
        if head is None:
            return True
        if t.rel in SUBJECT_RELS and head.id in nominal:
            return False   # «Мысли — … нежные»
        # an argument of a verb across a dash: «Судьба — опять столкнет»
        return not (_is_finite(head) and t.rel in (*SUBJECT_RELS, "obj", "iobj", "obl"))


def collect_predication(tokens: list[Token], sentences: list[Sentence], lines: list[Line],
                        readings: Callable[[Token], set[Reading]] | None = None,
                        is_predicative: Callable[[Token], bool] | None = None) -> Predication:
    """``readings`` gives the dictionary readings of a token (case, number, gender) and
    ``is_predicative`` tells impersonal predicates («надо», «тепло»); without them only
    the tagger's features are used."""
    children: dict[str, list[Token]] = defaultdict(list)
    for t in tokens:
        if t.head_id:
            children[t.head_id].append(t)

    by_sentence: dict[int, list[Token]] = defaultdict(list)
    for t in tokens:
        by_sentence[t.sent_id].append(t)
    verbless: dict[str, str] = {}
    for sentence_tokens in by_sentence.values():
        verbless.update(_NominalPredicates(sentence_tokens, children, readings, is_predicative).find())

    mentions: list[PredicateMention] = []
    for t in tokens:
        kind = _verbal_kind(t) or verbless.get(t.id)
        if kind is None:
            continue
        mentions.append(PredicateMention(
            token_id=t.id, text=t.text, lemma=t.lemma, kind=kind,
            verb_class=verb_class(t) if kind == "finite" else None,
            sent_id=t.sent_id, line_id=t.line_id, start=t.start, stop=t.stop,
        ))

    word_tokens = [t for t in tokens if t.pos not in NON_WORD_POS]
    n_words = len(word_tokens)
    share = lambda n: round(100 * n / n_words, 1) if n_words else 0.0

    kind_counts = Counter(m.kind for m in mentions)
    kinds = [
        {"kind": kind, "label": label, "count": kind_counts.get(kind, 0), "share": share(kind_counts.get(kind, 0))}
        for kind, label in KIND_LABELS.items()
    ]

    nominalizations = Counter((t.lemma or t.text).lower() for t in tokens if is_nominalization(t))
    nominalization_words = [
        {"word": w, "count": n}
        for w, n in sorted(nominalizations.items(), key=lambda item: (-item[1], sort_key(item[0])))
    ]

    finite = [m for m in mentions if m.kind == "finite"]
    class_counts = Counter(m.verb_class for m in finite)
    verb_classes = []
    for key, label in VERB_CLASS_LABELS.items():
        lemmas = Counter((m.lemma or m.text).lower() for m in finite if m.verb_class == key)
        verb_classes.append({
            "key": key, "label": label, "count": class_counts.get(key, 0),
            "share": round(100 * class_counts.get(key, 0) / len(finite), 1) if finite else 0.0,
            "words": [{"word": w, "count": n}
                      for w, n in sorted(lemmas.items(), key=lambda item: (-item[1], sort_key(item[0])))],
        })

    sentence_units = _units(mentions, sentences, "sent_id", Counter(t.sent_id for t in word_tokens))
    line_units = _units(mentions, lines, "line_id", Counter(t.line_id for t in word_tokens)) if lines else []
    verb_free_lines = sum(u.verb_free for u in line_units)
    run = longest = 0
    for u in line_units:
        run = run + 1 if u.verb_free else 0
        longest = max(longest, run)

    n_nonfinite = sum(kind_counts.get(k, 0) for k in NON_FINITE_KINDS)
    n_nominal = kind_counts.get("nominal", 0) + kind_counts.get("nominative", 0)
    densities = {
        "verb_density": share(kind_counts.get("finite", 0) + n_nonfinite),
        "finite_density": share(kind_counts.get("finite", 0)),
        "nonfinite_density": share(n_nonfinite),
        "nominal_predicate_density": share(n_nominal),
        "nominalization_density": share(sum(nominalizations.values())),
        "noun_adj_share": share(sum(t.pos in ("NOUN", "PROPN", "ADJ") for t in word_tokens)),
    }
    return Predication(
        words=n_words,
        kinds=kinds,
        nominalizations=sum(nominalizations.values()),
        densities=densities,
        verb_classes=verb_classes,
        sentences=sentence_units,
        lines=line_units,
        verb_free_sentences=sum(u.verb_free for u in sentence_units),
        verb_free_lines=verb_free_lines,
        verb_free_line_ratio=round(100 * verb_free_lines / len(line_units), 1) if line_units else None,
        longest_verb_free_run=longest,
        mentions=mentions,
        nominalization_words=nominalization_words,
    )


def _units(mentions: list[PredicateMention], units: list, attr: str, words: Counter) -> list[UnitPredication]:
    by_unit: dict[int, Counter] = defaultdict(Counter)
    for m in mentions:
        key = getattr(m, attr)
        if key is not None:
            by_unit[key][m.kind] += 1
    out = []
    for unit in units:
        c = by_unit.get(unit.id, Counter())
        n_words = words.get(unit.id, 0)
        finite = c.get("finite", 0)
        out.append(UnitPredication(
            id=unit.id, words=n_words, finite=finite,
            nonfinite=sum(c.get(k, 0) for k in NON_FINITE_KINDS),
            nominal=c.get("nominal", 0) + c.get("nominative", 0),
            verb_free=n_words > 0 and finite == 0,
        ))
    return out
