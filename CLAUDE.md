# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A Flask web app that analyses Russian text with [Natasha](https://github.com/natasha/natasha): POS tags and
statistics for every word (stage 1), per person/object the adjectives that describe it, derived from the
dependency tree (stage 2), and the predication profile of the text (stage 3: finite vs non-finite vs nominal
predicates, verb-free verse lines, deverbal nouns, action/state/perception verbs). UI strings, labels and error messages are in Russian; code and comments are in English.
README.md documents the API response shape and the linguistic rules in detail; keep it in sync when changing either.

## Commands

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt   # setup
.venv/bin/python app.py                        # serve on http://127.0.0.1:5001 (PORT env overrides)
.venv/bin/python -m pytest                     # all tests
.venv/bin/python -m pytest tests/test_adjectives.py -k predicative   # one test
.venv/bin/python evaluate.py                   # link precision/recall on tests/gold/; --update-baseline after an accepted change
```

No linter or formatter is configured. `.claude/launch.json` launches the Flask app the same way on port 5001.

`setuptools<80` is pinned on purpose: pymorphy2 (Natasha's lemmatizer) imports `pkg_resources`. Don't bump it.

## Architecture

Two layers with a strict dependency direction: `text_analysis/` is a framework-independent library; `app.py` is a thin
Flask wrapper (decodes uploads as UTF-8 or Windows-1251, enforces size limits, returns compact non-ASCII JSON).

**`text_analysis/analyzer.py`** — `RussianAnalyzer.analyze(text)` runs the Natasha pipeline (`ParagraphSegmenter`, a
razdel segmenter where a blank line always ends a sentence → morph tagger → syntax parser → NER → lemmatize) and converts the result into plain dataclasses (`Token`, `Sentence`, `Span`,
`Stats`, `AnalysisResult`; `to_dict()` is what the API returns). Models cost ~200 MB and load once per process:
always go through `get_analyzer()`, never construct `RussianAnalyzer` ad hoc. Tests share one module-scoped result
for the same reason.

Post-processing that corrects the news-trained tagger lives here and is worth knowing before touching tags or lemmas:
- verse normalisation: line-initial capitals that don't start a sentence are lowercased *before* parsing, but only
  single Cyrillic letters change, so offsets into the original text stay valid (`normalize_verse=False` disables it).
  Words with a plausible proper-name reading (pymorphy score ≥ `_PROPER_MIN_SCORE`), all-caps words, and the first
  line after a blank line are left alone;
- dictionary POS correction: a word tagged NOUN/ADJ/VERB that pymorphy knows only under another of those tags is
  retagged; a PROPN known only as an adjective («Усталый Петров») or only as a verb («Войди на закате») becomes
  ADJ/VERB unless it is a whole NER span;
- derived tags `PRT` (participle) and `CONV` (gerund) that UD folds into VERB/ADJ; the tagger's tag is kept in `ud_pos`;
- adjectival participles get a masculine-nominative lemma («потрёпанный») instead of the infinitive.

Verse is told from prose by layout (`detect_form`: ≥ 3 non-empty lines, median ≤ 9 words per line, ≥ 40 % of
lines not ending a sentence; `analyze(form=...)` forces it). For verse, `Line` objects (1-based `id`, `stanza`,
offsets, `words`) are first-class and every token carries a `line_id`; prose gets no lines and `line_id=None`.

Token `id`s are Natasha's `"<sent>_<index>"` strings; `head_id`/`rel` give the dependency tree; every token and span
carries character offsets into the *original* text, and the frontend relies on that for highlighting.

**`text_analysis/adjectives.py`** — `collect_adjectives(tokens, spans, span_of, resolve_pronouns)` builds `_Tree`
(parent/children/prev-token indexes plus a name index), lists every noun/name/pronoun `Mention`, resolves
third-person and relative pronouns to an antecedent `Mention` (`_resolve_pronouns`: window of 2 sentences,
gender/number agreement, scored by recency, subjecthood, kind), and resolves each adjective to a target noun with a relation kind, which is only
ever `attributive` or `predicative`: amod (also reached through `conj` chains, and onto a substantivised adjective) is
attributive; an adjective with its own subject (checked *before* following `conj`), a coordinated predicate borrowing
the first conjunct's subject, and an xcomp resolved to its object/subject controller («считал книгу важной») are all
predicative; `_displaced` and `_postposed` are attributive fallbacks for parser slips on verse. Inferred links
(predicative, fallbacks) require gender/number agreement via `agrees()` so adverbs mis-tagged as short adjectives are
not attached. Name handling: `map_tokens_to_spans` is the single linear token→span pass shared with the analyzer;
`_trim_name` drops adjectives NER swallowed at a span's edge; person-like spans (PER, or animate PROPNs whatever the
NER type) are merged by `_canonical_names` only when a name has exactly one longer superset, and a span-less animate
PROPN joins a name if exactly one known name contains its lemma. Entities are classified `person` / `object` /
`pronoun` and everything is sorted with `sort_key` (alphabetical, Cyrillic-aware). An adjective reached through a
resolved pronoun carries `via="pronoun"` and the pronoun occurrence `pronoun=True`.

**`text_analysis/predication.py`** — `collect_predication(tokens, sentences, lines)` classifies every predicate
token (`finite`, `infinitive`, `participle`, `gerund`, `nominal` = has a `cop`/subject child or a short-form root,
`nominative` = noun root with neither; a token that is itself a subject is never a predicate), counts
nominalisations by suffix (`NOMINALIZATION_SUFFIXES`, deverbal only, ё folded) and sorts finite verbs by lemma
into `STATE_VERBS` / `PERCEPTION_VERBS` / action. Per-unit counts go by verse line (verse) and by sentence
(always); a VERB without `VerbForm` counts as finite because dictionary-retagged verbs carry no verb features.
Densities are per 100 word tokens and keep the names of the Balmont corpus study they were taken from.

**Quality gate**: `tests/gold/*.json` are annotated texts; `tests/test_gold.py` fails if `evaluate.py`'s total link
F1 drops below `tests/gold/baseline.json`. When a rule change is a deliberate improvement, add or fix gold links,
then run `evaluate.py --update-baseline` and commit the baseline with the change.

**`templates/index.html`** — the whole frontend: vanilla JS that POSTs the form to `/api/analyze` and renders
collapsible, lazily built panels (token table with search/POS filter and paged rendering for long texts, frequency
lists, entity cards with in-sentence highlighting by offsets). `POS_LABELS` is injected from the analyzer module.

## Testing conventions

Tests run the real Natasha models on short Russian fixtures (no mocking), so they assert on linguistic behaviour
(«старый профессор» → attributive link). When fixing a parser/tagger slip, add the offending phrase as a test case;
`tests/test_adjectives.py` shows the pattern, including building `Token` objects by hand for unit-level checks of
`agrees` and `collect_adjectives`.
