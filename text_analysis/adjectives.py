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
    from .analyzer import Sentence, Span, Token

TARGET_POS = {"NOUN", "PROPN", "PRON"}
SUBJECT_RELS = ("nsubj", "nsubj:pass", "csubj")
OBJECT_RELS = ("obj", "iobj")
MAX_CONJ_DEPTH = 5

KIND_LABELS = {"person": "лицо", "object": "предмет", "pronoun": "местоимение"}


@dataclass
class AdjectiveMention:
    lemma: str
    text: str
    token_id: str
    sent_id: int
    relation: str          # "attributive" | "predicative"
    target_text: str       # surface form of the noun in this sentence
    sentence: str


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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class _Tree:
    """Indexes tokens and spans for quick navigation."""

    def __init__(self, tokens: list[Token], spans: list[Span]):
        self.by_id = {t.id: t for t in tokens}
        self.children: dict[str, list[Token]] = defaultdict(list)
        for t in tokens:
            if t.head_id:
                self.children[t.head_id].append(t)
        self.span_of: dict[str, Span] = {}
        for span in spans:
            for t in tokens:
                if t.start >= span.start and t.stop <= span.stop:
                    self.span_of[t.id] = span
        self.canonical = self._person_aliases(spans)

    @staticmethod
    def _person_aliases(spans: list[Span]) -> dict[str, str]:
        """Map each PER name to the longest name that contains all its words.

        "Петров" -> "Иван Петров" when both occur in the text, so mentions by
        surname or first name alone are grouped with the full name.
        """
        names = {(s.normal or s.text) for s in spans if s.type == "PER"}
        words = {n: set(n.lower().split()) for n in names}
        canonical = {}
        for name in names:
            candidates = [m for m in names if words[name] <= words[m]]
            canonical[name] = max(candidates, key=lambda m: (len(words[m]), len(m)))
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
        if adj.rel == "amod" and head is not None:
            return (head, "attributive") if head.pos in TARGET_POS else None
        if adj.rel == "conj" and head is not None and head.pos == "ADJ":
            return self.resolve_target(head, depth + 1)
        subj = self.child(adj, SUBJECT_RELS) or (self.subject_of(adj) if adj.rel == "conj" else None)
        if subj is not None:
            return (subj, "predicative") if subj.pos in TARGET_POS else None
        if adj.rel == "xcomp" and head is not None:
            controller = self.child(head, OBJECT_RELS) or self.subject_of(head)
            if controller is not None and controller.pos in TARGET_POS:
                return controller, "predicative"
        return None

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

    def entity_key(self, target: Token) -> tuple[str, str, str, str | None]:
        """Return (key, label, kind, ner) for a target token."""
        span = self.span_of.get(target.id)
        if span is not None:
            label = span.normal or span.text
            label = self.canonical.get(label, label)
            kind = "person" if span.type == "PER" else "object"
            return label.lower(), label, kind, span.type
        lemma = (target.lemma or target.text).lower()
        if target.pos == "PRON":
            kind = "pronoun"
        elif target.feats.get("Animacy") == "Anim":
            kind = "person"
        else:
            kind = "object"
        return lemma, lemma, kind, None


def collect_adjectives(
    tokens: list[Token], spans: list[Span], sentences: list[Sentence]
) -> list[EntityAdjectives]:
    tree = _Tree(tokens, spans)
    sentence_text = {s.id: s.text for s in sentences}

    entities: dict[str, EntityAdjectives] = {}
    groups: dict[str, dict[str, AdjectiveGroup]] = defaultdict(dict)

    for adj in tokens:
        if adj.pos != "ADJ":
            continue
        resolved = tree.resolve_target(adj)
        if resolved is None:
            continue
        target, relation = resolved
        key, label, kind, ner = tree.entity_key(target)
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
            sentence=sentence_text.get(adj.sent_id, ""),
        ))

    # Count how often each entity itself is mentioned (a multi-token name counts once).
    seen_spans: set[tuple[int, int]] = set()
    for t in tokens:
        if t.pos not in TARGET_POS:
            continue
        span = tree.span_of.get(t.id)
        if span is not None:
            if (span.start, span.stop) in seen_spans:
                continue
            seen_spans.add((span.start, span.stop))
        key = tree.entity_key(t)[0]
        if key in entities:
            entities[key].mentions += 1

    for key, entity in entities.items():
        entity.adjectives = sorted(groups[key].values(), key=lambda g: (-g.count, g.lemma))
        entity.adjective_count = sum(g.count for g in entity.adjectives)

    return sorted(entities.values(), key=lambda e: (-e.adjective_count, -e.mentions, e.label))
