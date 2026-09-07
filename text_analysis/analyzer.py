"""Core analysis pipeline.

Wraps the Natasha stack (razdel -> slovnet morph tagger -> slovnet syntax
parser -> pymorphy lemmatizer). Stage 1 exposes per-token part-of-speech
tags plus summary statistics, but the full syntax tree (head/relation) and
sentence boundaries are already kept in the result so later stages (for
example "all adjectives attached to a given noun") can build on the same
output without re-running the models.
"""
from __future__ import annotations

import threading
from collections import Counter
from dataclasses import dataclass, field, asdict
from typing import Any

from natasha import (
    Doc,
    MorphVocab,
    NewsEmbedding,
    NewsMorphTagger,
    NewsSyntaxParser,
    Segmenter,
)

# Universal Dependencies POS tags emitted by slovnet, with Russian labels for the UI.
POS_LABELS: dict[str, str] = {
    "NOUN": "существительное",
    "PROPN": "имя собственное",
    "ADJ": "прилагательное",
    "VERB": "глагол",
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


@dataclass
class Token:
    id: str            # natasha id, "<sentence>_<index>", e.g. "1_4"
    sent_id: int       # 1-based sentence number
    text: str
    start: int         # character offsets into the original text
    stop: int
    pos: str           # UD tag, e.g. NOUN
    pos_label: str     # human-readable Russian label
    lemma: str | None
    feats: dict[str, str] = field(default_factory=dict)
    head_id: str | None = None   # syntax head token id ("1_0" means root)
    rel: str | None = None       # UD dependency relation, e.g. amod, nsubj


@dataclass
class Sentence:
    id: int
    text: str
    start: int
    stop: int


@dataclass
class Stats:
    total_tokens: int
    word_tokens: int
    sentences: int
    unique_lemmas: int
    pos_counts: list[dict[str, Any]]   # sorted by count desc


@dataclass
class AnalysisResult:
    text: str
    sentences: list[Sentence]
    tokens: list[Token]
    stats: Stats

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RussianAnalyzer:
    """Loads the Natasha models once and analyses texts.

    Model loading takes well under a second and ~200 MB of RAM, but it should
    still happen once per process; use :func:`get_analyzer` for a shared
    instance.
    """

    def __init__(self) -> None:
        self.segmenter = Segmenter()
        self.morph_vocab = MorphVocab()
        embedding = NewsEmbedding()
        self.morph_tagger = NewsMorphTagger(embedding)
        self.syntax_parser = NewsSyntaxParser(embedding)

    def analyze(self, text: str) -> AnalysisResult:
        doc = Doc(text)
        doc.segment(self.segmenter)
        doc.tag_morph(self.morph_tagger)
        doc.parse_syntax(self.syntax_parser)
        for token in doc.tokens:
            token.lemmatize(self.morph_vocab)

        sentences = [
            Sentence(id=i, text=s.text, start=s.start, stop=s.stop)
            for i, s in enumerate(doc.sents, start=1)
        ]
        tokens = [
            Token(
                id=t.id,
                sent_id=int(t.id.split("_")[0]),
                text=t.text,
                start=t.start,
                stop=t.stop,
                pos=t.pos or "X",
                pos_label=POS_LABELS.get(t.pos or "X", t.pos or "X"),
                lemma=t.lemma,
                feats=dict(t.feats or {}),
                head_id=t.head_id,
                rel=t.rel,
            )
            for t in doc.tokens
        ]
        return AnalysisResult(
            text=text,
            sentences=sentences,
            tokens=tokens,
            stats=self._stats(tokens, len(sentences)),
        )

    @staticmethod
    def _stats(tokens: list[Token], n_sentences: int) -> Stats:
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
            sentences=n_sentences,
            unique_lemmas=len({(t.lemma or t.text).lower() for t in word_tokens}),
            pos_counts=pos_counts,
        )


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
