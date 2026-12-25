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
from typing import Any, Callable, TYPE_CHECKING

if TYPE_CHECKING:  # avoid a circular import at runtime
    from .analyzer import Span, Token

TARGET_POS = {"NOUN", "PROPN", "PRON"}
SUBJECT_RELS = ("nsubj", "nsubj:pass", "csubj")
OBJECT_RELS = ("obj", "iobj")
# relations the parser gives to nominal arguments; an adjective carrying one of
# these is usually a displaced attribute ("Последний отдали сигнал")
NOMINAL_RELS = {"nsubj", "nsubj:pass", "obj", "iobj", "obl", "nmod"}
MAX_CONJ_DEPTH = 5
# how far (in tokens) the parser-independent fallback looks for the noun of an
# adjective, and what may stand between them ("чистой, холодной и тёмной воды")
NEARBY_FULL = 5
NEARBY_SHORT = 4
NEARBY_BETWEEN_POS = {"ADJ", "PRT", "DET", "CCONJ", "ADV", "PART"}
NEARBY_BETWEEN_TEXT = {",", "-", "–", "—"}

# (case, number, gender) of one dictionary reading of a word; None where it has no such feature
Reading = tuple["str | None", "str | None", "str | None"]
# tags the NER tagger sometimes swallows at the edge of a name ("Старый Петров")
NAME_EDGE_POS = {"ADJ", "PRT", "DET", "NUM", "PUNCT", "SYM", "X"}

KIND_LABELS = {"person": "лицо", "object": "предмет", "pronoun": "местоимение"}

# pronoun coreference: how many sentences back an antecedent may be
PRONOUN_WINDOW = 2
PERSONAL_PRONOUNS = {"он", "она", "оно", "они"}
RELATIVE_PRONOUN = "который"
# words the tagger calls adjectives that do not describe anything
NON_DESCRIPTIVE = {"сам", "самый", "весь", "такой", "какой", "этот", "тот", "свой",
                   "каждый", "всякий", "любой", "другой", "иной", "некоторый"}


@dataclass
class AdjectiveMention:
    lemma: str
    text: str
    token_id: str
    sent_id: int
    relation: str          # "attributive" | "predicative"
    target_text: str       # surface form of the noun (or pronoun) in this sentence
    target_id: str         # id of the Occurrence this adjective belongs to
    start: int = 0         # character offsets of the adjective in the original text
    stop: int = 0
    via: str | None = None  # "pronoun" when the target was a pronoun resolved to this entity


@dataclass
class Occurrence:
    """One mention of the entity in the text (a multi-token name counts once)."""
    id: str                # id of the (first) token of the mention
    text: str
    sent_id: int           # look the sentence up in AnalysisResult.sentences
    start: int = 0         # character offsets of the mention in the original text
    stop: int = 0
    pronoun: bool = False  # a pronoun resolved to this entity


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
    pronoun_mentions: int = 0   # occurrences that are pronouns resolved to this entity

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Mention:
    """One occurrence of a noun, name or pronoun, as seen by pronoun resolution."""
    token: Token
    occ: Occurrence
    key: str
    label: str
    kind: str
    ner: str | None
    gender: str | None
    number: str | None
    is_subject: bool
    plural_pair: bool          # head of a coordinated pair ("Маша и Петя"), a target for "они"
    antecedent: "Mention | None" = None

    @property
    def sent_id(self) -> int:
        return self.token.sent_id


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

    def __init__(self, tokens: list[Token], spans: list[Span], span_of: dict[str, Span] | None = None,
                 readings: Callable[[Token], set[Reading]] | None = None):
        self.by_id = {t.id: t for t in tokens}
        self._readings = readings
        self._reading_cache: dict[str, set[Reading]] = {}
        self.sentences: dict[int, list[Token]] = defaultdict(list)
        self.position: dict[str, int] = {}   # token id -> index in its sentence
        for t in tokens:
            self.position[t.id] = len(self.sentences[t.sent_id])
            self.sentences[t.sent_id].append(t)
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
            if name.type != "PER" and not any(t.pos == "PROPN" for t in kept):
                continue  # a common noun the tagger took for a place or organisation: not a name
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
            if self.compatible(adj, head):
                return head, "attributive"
            # a head that cannot agree ("лучших дней живые были": живые -> дней) gives
            # way to a neighbour that does, but stays if there is none ("два больших дома")
            return self._nearby(adj) or (head, "attributive")
        # a participle clause ("книга, лежащая на столе")
        if (adj.pos == "PRT" and adj.rel == "acl" and head is not None
                and head.pos in ("NOUN", "PROPN") and self.compatible(adj, head)):
            return head, "attributive"
        # substantivised adjective as the noun ("старый больной попросил воды")
        if (adj.rel == "amod" and head is not None and head.pos == "ADJ"
                and head.rel in NOMINAL_RELS and agrees(adj, head, case=True)):
            return head, "attributive"
        return (self._by_predicate(adj, head, depth) or self._displaced(adj)
                or self._postposed(adj) or self._nearby(adj))

    def _by_predicate(self, adj: Token, head: Token | None, depth: int) -> tuple[Token, str] | None:
        """Links through a subject, a coordinated adjective or a controlling verb."""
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
        return None

    def readings(self, t: Token) -> set[Reading]:
        if self._readings is None:
            return set()
        if t.id not in self._reading_cache:
            self._reading_cache[t.id] = self._readings(t)
        return self._reading_cache[t.id]

    def compatible(self, adj: Token, noun: Token, nominative: bool = False) -> bool:
        """Can the two words agree under some pair of dictionary readings? The
        tagger's own features are often wrong on verse («тени» as genitive
        singular), so they are used only for words the dictionary does not know.
        ``nominative`` asks for a subject of a short-form predicate instead."""
        adj_readings, noun_readings = self.readings(adj), self.readings(noun)
        if not adj_readings or not noun_readings:
            return agrees(adj, noun, case=not nominative) and (
                not nominative or noun.feats.get("Case") == "Nom")
        for adj_case, adj_num, adj_gen in adj_readings:
            for case, num, gen in noun_readings:
                if (case != "Nom") if nominative else (adj_case and case and adj_case != case):
                    continue
                if adj_num and num and adj_num != num:
                    continue
                if adj_num == "Plur" or not adj_gen or not gen or adj_gen == gen:
                    return True
        return False

    def _nearby(self, adj: Token) -> tuple[Token, str] | None:
        """Last resort that ignores the parse: a full form takes the nearest noun
        after it, then before it, with nothing but other modifiers in between; a
        short form ("Глаза бездонны") takes the nearest nominative on either side.
        Neuter short forms are skipped, being mostly adverbs («уныло»)."""
        sentence, i = self.sentences[adj.sent_id], self.position[adj.id]
        if _is_full_form(adj):
            for step in (1, -1):
                for d in range(1, NEARBY_FULL + 1):
                    j = i + step * d
                    if not 0 <= j < len(sentence):
                        break
                    t = sentence[j]
                    if t.pos in ("NOUN", "PROPN"):
                        if self.compatible(adj, t):
                            return t, "attributive"
                        break
                    if t.pos not in NEARBY_BETWEEN_POS and t.text not in NEARBY_BETWEEN_TEXT:
                        break
            return None
        if adj.feats.get("Variant") == "Short" and adj.feats.get("Gender") != "Neut":
            for d in range(1, NEARBY_SHORT + 1):
                for j in (i - d, i + d):
                    if (0 <= j < len(sentence) and sentence[j].pos in TARGET_POS
                            and self.compatible(adj, sentence[j], nominative=True)):
                        return sentence[j], "predicative"
        return None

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

    def _predicative(self, adj: Token, target: Token) -> tuple[Token, str] | None:
        """Predicative links are inferred, not given by the parser, so demand that
        the adjective agrees with the noun: a short neuter form coordinated with a
        verb ("ходили важно") is an adverb, not a description of the subject."""
        if target.pos not in TARGET_POS or not agrees(adj, target):
            return None
        # a full-form predicate is nominative or instrumental, never «неведомую»
        cases = {case for case, _, _ in self.readings(adj)}
        if cases and not cases & {None, "Nom", "Ins"}:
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


def _mentions(tree: _Tree, tokens: list[Token]) -> list[Mention]:
    """Every noun, name and pronoun occurrence in text order (a multi-token name once)."""
    mentions: list[Mention] = []
    seen: set[str] = set()
    for t in tokens:
        if t.pos not in TARGET_POS:
            continue
        m = _mention(tree, t)
        if m is None or m.occ.id in seen:
            continue
        seen.add(m.occ.id)
        mentions.append(m)
    return mentions


def _mention(tree: _Tree, t: Token) -> Mention | None:
    key, label, kind, ner = tree.entity_key(t)
    if len(key) < 2 and t.pos != "PRON":
        return None  # a stray letter ("а", "и") that the tagger took for a noun; «я» stays
    pair = any(c.rel == "conj" and c.pos in ("NOUN", "PROPN") for c in tree.children.get(t.id, ()))
    return Mention(
        token=t, occ=tree.occurrence(t), key=key, label=label, kind=kind, ner=ner,
        gender=t.feats.get("Gender"), number=t.feats.get("Number"),
        is_subject=t.rel in SUBJECT_RELS, plural_pair=pair,
    )


def _pronoun_agrees(pron: Mention, cand: Mention) -> bool:
    if pron.number == "Plur":
        return cand.number == "Plur" or cand.plural_pair
    if cand.number == "Plur":
        return False
    return not (pron.gender and cand.gender and pron.gender != cand.gender)


def _resolve_pronouns(tree: _Tree, mentions: list[Mention]) -> None:
    """Rule-based coreference for third-person pronouns: the best-scoring earlier
    mention within PRONOUN_WINDOW sentences that agrees in number and gender,
    preferring the same sentence, subjects, persons (objects for "оно") and a
    noun already referred to in this sentence. Relative pronouns ("которая")
    take the noun their clause modifies. Unresolved pronouns stay pronouns."""
    by_occ = {m.occ.id: m for m in mentions}
    referred: dict[int, set[str]] = defaultdict(set)   # sentence -> antecedent occurrence ids
    for i, m in enumerate(mentions):
        if m.kind != "pronoun":
            continue
        lemma = (m.token.lemma or m.token.text).lower()
        if lemma == RELATIVE_PRONOUN:
            m.antecedent = _relative_antecedent(tree, m.token, by_occ)
        elif lemma in PERSONAL_PRONOUNS and m.token.feats.get("Person") == "3":
            m.antecedent = _personal_antecedent(m, mentions[:i], referred[m.sent_id])
        if m.antecedent is not None:
            referred[m.sent_id].add(m.antecedent.occ.id)


def _relative_antecedent(tree: _Tree, pron: Token, by_occ: dict[str, Mention]) -> Mention | None:
    node = pron
    for _ in range(MAX_CONJ_DEPTH):
        node = tree.head(node)
        if node is None:
            return None
        if node.rel in ("acl:relcl", "acl"):
            noun = tree.head(node)
            if noun is None:
                return None
            m = by_occ.get(tree.occurrence(noun).id)
            return m if m is not None and m.kind != "pronoun" else None
    return None


def _personal_antecedent(pron: Mention, earlier: list[Mention], referred: set[str]) -> Mention | None:
    wanted_kind = "object" if pron.gender == "Neut" and pron.number != "Plur" else "person"
    best, best_score = None, None
    for cand in reversed(earlier):            # most recent first, so ties keep the nearest
        distance = pron.sent_id - cand.sent_id
        if distance > PRONOUN_WINDOW:
            break
        if cand.kind == "pronoun" or not _pronoun_agrees(pron, cand):
            continue
        score = (PRONOUN_WINDOW + 1 - distance) + 2 * cand.is_subject \
            + 2 * (cand.kind == wanted_kind) + (cand.occ.id in referred)
        if best is None or score > best_score:
            best, best_score = cand, score
    return best


def collect_adjectives(
    tokens: list[Token], spans: list[Span], span_of: dict[str, Span] | None = None,
    resolve_pronouns: bool = True, readings: Callable[[Token], set[Reading]] | None = None,
) -> list[EntityAdjectives]:
    """``span_of`` (token id -> span) may be passed when the caller has already
    computed it with :func:`map_tokens_to_spans`. With ``resolve_pronouns`` the
    adjectives of "он"/"она"/"они"/"который" go to the noun they refer to. ``readings`` gives the
    dictionary readings of a token; without it agreement is checked on its features."""
    tree = _Tree(tokens, spans, span_of, readings)

    mentions = _mentions(tree, tokens)
    if resolve_pronouns:
        _resolve_pronouns(tree, mentions)
    by_occ: dict[str, Mention] = {m.occ.id: m for m in mentions}

    entities: dict[str, EntityAdjectives] = {}
    groups: dict[str, dict[str, AdjectiveGroup]] = defaultdict(dict)

    for adj in tokens:
        if adj.pos not in ("ADJ", "PRT"):
            continue
        if not any(ch.isalpha() for ch in adj.text):
            continue  # "1" in "Глава 1" tagged as an adjective
        lemma = (adj.lemma or adj.text).lower()
        if lemma in NON_DESCRIPTIVE:
            continue
        resolved = tree.resolve_target(adj)
        if resolved is None:
            continue
        target, relation = resolved
        mention = by_occ.get(tree.occurrence(target).id)
        if mention is None:                      # a substantivised adjective ("больной")
            mention = _mention(tree, target)
            if mention is None:
                continue
            mentions.append(mention)
            by_occ[mention.occ.id] = mention
        entity_mention = mention.antecedent or mention
        key = entity_mention.key
        if key not in entities:
            entities[key] = EntityAdjectives(
                key=key, label=entity_mention.label, kind=entity_mention.kind,
                kind_label=KIND_LABELS[entity_mention.kind], ner=entity_mention.ner,
                mentions=0, adjective_count=0,
            )
        group = groups[key].setdefault(lemma, AdjectiveGroup(lemma=lemma, count=0))
        group.count += 1
        group.mentions.append(AdjectiveMention(
            lemma=lemma, text=adj.text, token_id=adj.id, sent_id=adj.sent_id,
            relation=relation, target_text=target.text, target_id=mention.occ.id,
            start=adj.start, stop=adj.stop,
            via="pronoun" if mention.antecedent is not None else None,
        ))

    # Every occurrence of each entity, with or without adjectives, resolved pronouns included.
    for m in mentions:
        entity_mention = m.antecedent or m
        entity = entities.get(entity_mention.key)
        if entity is None:
            continue
        occ = m.occ
        if m.antecedent is not None:
            occ = Occurrence(id=occ.id, text=occ.text, sent_id=occ.sent_id,
                             start=occ.start, stop=occ.stop, pronoun=True)
        entity.occurrences.append(occ)

    for key, entity in entities.items():
        entity.occurrences.sort(key=lambda o: o.start)
        entity.mentions = len(entity.occurrences)
        entity.pronoun_mentions = sum(o.pronoun for o in entity.occurrences)
        entity.adjectives = sorted(groups[key].values(), key=lambda g: sort_key(g.lemma))
        entity.adjective_count = sum(g.count for g in entity.adjectives)

    return sorted(entities.values(), key=lambda e: sort_key(e.label))
