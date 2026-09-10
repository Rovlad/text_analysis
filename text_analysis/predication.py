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
from typing import TYPE_CHECKING, Any

from .adjectives import SUBJECT_RELS, sort_key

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


def _predicate_kind(token: Token, children: list[Token]) -> str | None:
    """The predicate kind of a token, or None when it is not a predicate."""
    if token.pos == "PRT":
        return "participle"
    if token.pos == "CONV":
        return "gerund"
    if token.pos in ("VERB", "AUX"):
        if _is_finite(token):
            return "finite"
        return "infinitive" if token.feats.get("VerbForm") == "Inf" else None
    if token.pos not in NOMINAL_POS or token.rel in SUBJECT_RELS:
        return None   # a subject is never the predicate, whatever the parser hangs under it
    rels = {c.rel for c in children}
    if "cop" in rels or rels & set(SUBJECT_RELS):
        return "nominal"
    if token.rel == "root":
        if token.feats.get("Variant") == "Short":
            return "nominal"   # «Мне холодно», «Ночь тиха» parsed as root
        if token.pos in ("NOUN", "PROPN") and not any(_is_finite(c) for c in children):
            return "nominative"   # «Тишина вокруг.» «Ночь, улица, фонарь, аптека.»
    return None


def collect_predication(tokens: list[Token], sentences: list[Sentence], lines: list[Line]) -> Predication:
    children: dict[str, list[Token]] = defaultdict(list)
    for t in tokens:
        if t.head_id:
            children[t.head_id].append(t)

    mentions: list[PredicateMention] = []
    for t in tokens:
        kind = _predicate_kind(t, children.get(t.id, []))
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
