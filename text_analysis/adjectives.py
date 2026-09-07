"""Stage 2: collect the adjectives that describe each person or object.

Works purely on the dependency tree produced by :mod:`text_analysis.analyzer`.
An adjective is linked to its target noun through one of these patterns
(labels follow Universal Dependencies as emitted by slovnet):

* attributive  "старый профессор"          ADJ --amod--> NOUN
* coordinated  "старый и мудрый профессор"  ADJ --conj--> ADJ --amod--> NOUN
* predicative  "профессор был старым"       NOUN --nsubj--> ADJ (copula optional)
* controlled   "профессор казался усталым"  ADJ --xcomp--> VERB --nsubj--> NOUN
               "он считал книгу важной"     ADJ --xcomp--> VERB --obj--> NOUN

Targets are grouped by lemma, or by the normalised named-entity span when the
target is part of a name ("Иван Петров" and "Петров" both fall under the PER
span they belong to). Pronoun targets are kept in a separate "pronoun" group;
resolving them to the person they refer to is a job for a later stage.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, asdict
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:  # avoid a circular import at runtime
    from .analyzer import Span, Token

TARGET_POS = {"NOUN", "PROPN", "PRON"}
SUBJECT_RELS = ("nsubj", "nsubj:pass", "csubj")
OBJECT_RELS = ("obj", "iobj")
# relations the parser gives to nominal arguments; an adjective carrying one of
# these is usually a displaced attribute ("Последний отдали сигнал")
NOMINAL_RELS = {"nsubj", "nsubj:pass", "obj", "iobj", "obl", "nmod"}
MAX_CONJ_DEPTH = 5
# tags the NER tagger sometimes swallows at the edge of a name ("Старый Петров")
NAME_EDGE_POS = {"ADJ", "PRT", "DET"}

KIND_LABELS = {"person": "лицо", "object": "предмет", "pronoun": "местоимение"}


@dataclass
class AdjectiveMention:
    lemma: str
    text: str
    token_id: str
    sent_id: int
    relation: str          # "attributive" | "predicative"
    target_text: str       # surface form of the noun in this sentence
    target_id: str         # id of the Occurrence this adjective belongs to
    start: int = 0         # character offsets of the adjective in the original text
    stop: int = 0


@dataclass
class Occurrence:
    """One mention of the entity in the text (a multi-token name counts once)."""
    id: str                # id of the (first) token of the mention
    text: str
    sent_id: int           # look the sentence up in AnalysisResult.sentences
    start: int = 0         # character offsets of the mention in the original text
    stop: int = 0


@dataclass
class AdjectiveGroup:
    lemma: str
    count: int
    mentions: list[AdjectiveMention] = field(default_factory=list)


@dataclass
class EntityAdjectives:
    key: str               # grouping key (lemma or normalised name)
    label: str             # display name
    kind: str              # "person" | "object" | "pronoun"
    kind_label: str
    ner: str | None        # PER / LOC / ORG when the target is a named entity
    mentions: int          # how many times the entity itself occurs in the text
    adjective_count: int   # total adjective mentions
    adjectives: list[AdjectiveGroup] = field(default_factory=list)
    occurrences: list[Occurrence] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class _Name:
    """A named-entity span as used for grouping: adjectives the NER tagger
    swallowed at its edges are trimmed off, and ``first`` is its first token."""
    start: int
    stop: int
    text: str
    normal: str
    type: str
    first: Token
    person: bool           # PER, or made of animate proper nouns


def map_tokens_to_spans(tokens: list[Token], spans: list[Span]) -> dict[str, Span]:
    """Token id -> the named-entity span containing it, in one pass over both
    lists (tokens are in text order; spans do not overlap)."""
    spans = sorted(spans, key=lambda s: s.start)
    out: dict[str, Span] = {}
    j = 0
    for t in tokens:
        while j < len(spans) and spans[j].stop <= t.start:
            j += 1
        if j < len(spans) and t.start >= spans[j].start and t.stop <= spans[j].stop:
            out[t.id] = spans[j]
    return out


def _trim_name(span: Span, members: list[Token]) -> tuple[_Name, list[Token]]:
    """Drop adjectives from the edges of a span ("Старый Петров" -> "Петров");
    a span made of nothing but such tokens is kept as it is."""
    kept = list(members)
    while len(kept) > 1 and kept[0].pos in NAME_EDGE_POS:
        kept.pop(0)
    while len(kept) > 1 and kept[-1].pos in NAME_EDGE_POS:
        kept.pop()
    if len(kept) == len(members) or kept[0].pos in NAME_EDGE_POS:
        kept = list(members)
        start, stop, text, normal = span.start, span.stop, span.text, span.normal or span.text
    else:
        start, stop = kept[0].start, kept[-1].stop
        text = span.text[start - span.start:stop - span.start]
        normal = " ".join((t.lemma or t.text).capitalize() for t in kept)
    person = span.type == "PER" or all(
        t.pos == "PROPN" and t.feats.get("Animacy") == "Anim" for t in kept
    )
    return _Name(start, stop, text, normal, span.type, kept[0], person), kept


class _Tree:
    """Indexes tokens and spans for quick navigation."""

    def __init__(self, tokens: list[Token], spans: list[Span], span_of: dict[str, Span] | None = None):
        self.by_id = {t.id: t for t in tokens}
        self.prev: dict[str, Token] = {}
        for a, b in zip(tokens, tokens[1:]):
            if a.sent_id == b.sent_id:
                self.prev[b.id] = a
        self.children: dict[str, list[Token]] = defaultdict(list)
        for t in tokens:
            if t.head_id:
                self.children[t.head_id].append(t)
        if span_of is None:
            span_of = map_tokens_to_spans(tokens, spans)
        members: dict[tuple[int, int], list[Token]] = defaultdict(list)
        span_at: dict[tuple[int, int], Span] = {}
        for t in tokens:
            span = span_of.get(t.id)
            if span is not None:
                span_at[(span.start, span.stop)] = span
                members[(span.start, span.stop)].append(t)
        self.name_of: dict[str, _Name] = {}   # token id -> (trimmed) name it belongs to
        person_types: dict[str, list[str]] = defaultdict(list)
        for key, toks in members.items():
            name, kept = _trim_name(span_at[key], toks)
            for t in kept:
                self.name_of[t.id] = name
            if name.person:
                person_types[name.normal].append(name.type)
        self.canonical = self._canonical_names(set(person_types))
        # NER type reported for a person: PER if any of its mentions was tagged so
        self.person_type: dict[str, str] = {}
        for name, types in person_types.items():
            c = self.canonical[name]
            if "PER" in types or c not in self.person_type:
                self.person_type[c] = "PER" if "PER" in types else types[0]
        # name word -> canonical names containing it, for proper nouns NER missed
        self.names_by_word: dict[str, set[str]] = defaultdict(set)
        for c in set(self.canonical.values()):
            for w in c.lower().split():
                self.names_by_word[w].add(c)

    @staticmethod
    def _canonical_names(names: set[str]) -> dict[str, str]:
        """Map each person name to the one longer name that contains all its words.

        "Петров" -> "Иван Петров" when both occur in the text, so mentions by
        surname alone are grouped with the full name. A name that fits several
        longer names ("Иван" with "Иван Петров" and "Иван Сидоров") is left on
        its own rather than guessed.
        """
        words = {n: set(n.lower().split()) for n in names}
        canonical = {}
        for name in names:
            supers = [m for m in names if words[name] < words[m]]
            maximal = [m for m in supers if not any(words[m] < words[o] for o in supers)]
            canonical[name] = maximal[0] if len(maximal) == 1 else name
        return canonical

    def head(self, t: Token) -> Token | None:
        return self.by_id.get(t.head_id) if t.head_id else None

    def child(self, t: Token, rels: tuple[str, ...]) -> Token | None:
        for rel in rels:
            for c in self.children.get(t.id, ()):
                if c.rel == rel:
                    return c
        return None

    def resolve_target(self, adj: Token, depth: int = 0) -> tuple[Token, str] | None:
        """Return (target token, relation kind) for an adjective, if any."""
        if depth > MAX_CONJ_DEPTH:
            return None
        head = self.head(adj)
        if adj.rel == "amod" and head is not None and head.pos in TARGET_POS:
            return head, "attributive"
        # substantivised adjective as the noun ("старый больной попросил воды")
        if (adj.rel == "amod" and head is not None and head.pos == "ADJ"
                and head.rel in NOMINAL_RELS and agrees(adj, head, case=True)):
            return head, "attributive"
        # an adjective with its own subject is a predicate ("..., а Мария была весёлая"),
        # even when the parser coordinates it with an earlier adjective
        subj = self.child(adj, SUBJECT_RELS)
        if subj is not None:
            return self._predicative(adj, subj)
        if adj.rel == "conj" and head is not None and head.pos in ("ADJ", "PRT"):
            return self.resolve_target(head, depth + 1)
        if adj.rel == "conj":
            subj = self.subject_of(adj)
            if subj is not None:
                return self._predicative(adj, subj)
        if adj.rel == "xcomp" and head is not None:
            controller = self.child(head, OBJECT_RELS) or self.subject_of(head)
            if controller is not None:
                return self._predicative(adj, controller)
        return self._displaced(adj) or self._postposed(adj)

    def _displaced(self, adj: Token) -> tuple[Token, str] | None:
        """Inverted word order ("Последний отдали сигнал") makes the parser read
        the adjective as a noun argument of the verb. If exactly one noun that
        depends on the same verb agrees with it in gender, number and case,
        the adjective describes that noun."""
        if adj.rel not in NOMINAL_RELS or not _is_full_form(adj):
            return None
        head = self.head(adj)
        if head is None or head.pos not in ("VERB", "AUX"):
            return None
        candidates = [
            c for c in self.children.get(head.id, ())
            if c is not adj and c.pos in ("NOUN", "PROPN") and agrees(adj, c, case=True)
        ]
        if len(candidates) == 1:
            return candidates[0], "attributive"
        return None

    @staticmethod
    def _predicative(adj: Token, target: Token) -> tuple[Token, str] | None:
        """Predicative links are inferred, not given by the parser, so demand that
        the adjective agrees with the noun: a short neuter form coordinated with a
        verb ("ходили важно") is an adverb, not a description of the subject."""
        if target.pos not in TARGET_POS or not agrees(adj, target):
            return None
        return target, "predicative"

    def _postposed(self, adj: Token) -> tuple[Token, str] | None:
        """Fallback for a full-form adjective directly after a noun ("бухте сонной"),
        which the parser sometimes attaches elsewhere; require agreement."""
        prev = self.prev.get(adj.id)
        if prev is None or prev.pos not in ("NOUN", "PROPN") or not _is_full_form(adj):
            return None
        return (prev, "attributive") if agrees(adj, prev) else None

    def subject_of(self, verb: Token) -> Token | None:
        """Subject of a predicate; for a coordinated predicate without its own
        subject ("был усталым, но казался довольным") borrow the first conjunct's."""
        for _ in range(MAX_CONJ_DEPTH):
            subj = self.child(verb, SUBJECT_RELS)
            if subj is not None:
                return subj
            head = self.head(verb)
            if verb.rel != "conj" or head is None:
                return None
            verb = head
        return None

    def occurrence(self, target: Token) -> Occurrence:
        name = self.name_of.get(target.id)
        if name is not None:
            return Occurrence(id=name.first.id, text=name.text, sent_id=name.first.sent_id,
                              start=name.start, stop=name.stop)
        return Occurrence(id=target.id, text=target.text, sent_id=target.sent_id,
                          start=target.start, stop=target.stop)

    def entity_key(self, target: Token) -> tuple[str, str, str, str | None]:
        """Return (key, label, kind, ner) for a target token."""
        name = self.name_of.get(target.id)
        if name is not None:
            if name.person:
                label = self.canonical[name.normal]
                return label.lower(), label, "person", self.person_type[label]
            return name.normal.lower(), name.normal, "object", name.type
        lemma = (target.lemma or target.text).lower()
        if target.pos == "PROPN" and target.feats.get("Animacy") == "Anim":
            # a name NER missed in this sentence but found elsewhere ("Усталый Петров")
            names = self.names_by_word.get(lemma, ())
            if len(names) == 1:
                (label,) = names
                return label.lower(), label, "person", self.person_type[label]
            return lemma, lemma.capitalize(), "person", None
        if target.pos == "PRON":
            kind = "pronoun"
        elif target.feats.get("Animacy") == "Anim":
            kind = "person"
        else:
            kind = "object"
        return lemma, lemma, kind, None


def _is_full_form(adj: Token) -> bool:
    """Full (declinable) adjective with agreement features to check against."""
    if adj.feats.get("Variant") == "Short" or adj.feats.get("Degree") == "Cmp":
        return False
    return adj.feats.get("Gender") is not None or adj.feats.get("Number") == "Plur"


def agrees(adj: Token, target: Token, case: bool = False) -> bool:
    """Number and (for singular) gender agreement, optionally case too, where
    both sides carry the feature."""
    adj_num, target_num = adj.feats.get("Number"), target.feats.get("Number")
    if adj_num and target_num and adj_num != target_num:
        return False
    if adj_num != "Plur":
        adj_gen, target_gen = adj.feats.get("Gender"), target.feats.get("Gender")
        if adj_gen and target_gen and adj_gen != target_gen:
            return False
    if case:
        adj_case, target_case = adj.feats.get("Case"), target.feats.get("Case")
        if adj_case and target_case and adj_case != target_case:
            return False
    return True


def sort_key(word: str) -> str:
    """Alphabetical order for Russian: code-point order is right except that ё
    would sort after я."""
    return word.lower().replace("ё", "е")


def collect_adjectives(
    tokens: list[Token], spans: list[Span], span_of: dict[str, Span] | None = None
) -> list[EntityAdjectives]:
    """``span_of`` (token id -> span) may be passed when the caller has already
    computed it with :func:`map_tokens_to_spans`."""
    tree = _Tree(tokens, spans, span_of)

    entities: dict[str, EntityAdjectives] = {}
    groups: dict[str, dict[str, AdjectiveGroup]] = defaultdict(dict)
    target_ids: set[str] = set()   # tokens something was linked to (substantivised adjectives included)

    for adj in tokens:
        # adjectives, plus participles the tagger itself treated as adjectives ("потрёпанную книгу")
        if not (adj.pos == "ADJ" or (adj.pos == "PRT" and adj.ud_pos == "ADJ")):
            continue
        if not any(ch.isalpha() for ch in adj.text):
            continue  # "1" in "Глава 1" tagged as an adjective
        resolved = tree.resolve_target(adj)
        if resolved is None:
            continue
        target, relation = resolved
        target_ids.add(target.id)
        key, label, kind, ner = tree.entity_key(target)
        if len(key) < 2:
            continue  # a stray letter ("а", "и") that the tagger took for a noun
        if key not in entities:
            entities[key] = EntityAdjectives(
                key=key, label=label, kind=kind, kind_label=KIND_LABELS[kind],
                ner=ner, mentions=0, adjective_count=0,
            )
        lemma = (adj.lemma or adj.text).lower()
        group = groups[key].setdefault(lemma, AdjectiveGroup(lemma=lemma, count=0))
        group.count += 1
        group.mentions.append(AdjectiveMention(
            lemma=lemma, text=adj.text, token_id=adj.id, sent_id=adj.sent_id,
            relation=relation, target_text=target.text,
            target_id=tree.occurrence(target).id, start=adj.start, stop=adj.stop,
        ))

    # Every occurrence of each entity, with or without adjectives (a multi-token name counts once).
    seen: set[str] = set()
    for t in tokens:
        if t.pos not in TARGET_POS and t.id not in target_ids:
            continue
        key = tree.entity_key(t)[0]
        if key not in entities:
            continue
        occ = tree.occurrence(t)
        if occ.id in seen:
            continue
        seen.add(occ.id)
        entities[key].occurrences.append(occ)

    for key, entity in entities.items():
        entity.mentions = len(entity.occurrences)
        entity.adjectives = sorted(groups[key].values(), key=lambda g: sort_key(g.lemma))
        entity.adjective_count = sum(g.count for g in entity.adjectives)

    return sorted(entities.values(), key=lambda e: sort_key(e.label))
