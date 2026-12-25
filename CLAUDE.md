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

**`history.py`** — `History(path)` keeps API responses in SQLite (`data/history.db`; `HISTORY_DB` env or `app.config`
overrides; `tests/conftest.py` points it at a temp file). One row per digest of text + options, upserted by
`/api/analyze`; the response is a zlib JSON blob, so changing its shape means old rows still have the old shape: the
frontend must cope or `SCHEMA_VERSION` must get a migration. `ANALYZER_VERSION` is a digest of `text_analysis/*.py`, so
any edit there marks saved rows `outdated`.

**`assistant.py`** — `ask(analysis, question, history)` streams an answer about a stored API response as dicts
(`text`/`tool`, then exactly one `done`/`error`; errors never raise because the HTTP response has already started).
`Analysis` wraps the stored response; its lookups are the tools, run by the SDK's tool runner. Places are cited as
`[[n]]` (verse line, or sentence in prose) and `index.html` turns them into quotes from the real text. The context goes
into the first user message with a cache breakpoint: keep it deterministic and the history append-only. It lives
outside `text_analysis/` so that editing it does not mark saved rows `outdated`. `SYSTEM` describes the measures of
stage 3: update it when they change. Tests replace only the SDK's HTTP transport.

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
- dictionary verb-form correction (`_fix_verb_form`): when every verbal reading has one form, it overrides the tagger's
  («дрожа» → gerund, «потревожу» → finite); a "verb" with no verbal reading («бы», «угрюмо») is retagged, as is a
  function-word tag on a dictionary-only noun. `_take_reading` sets features along with the tag; never change `pos` alone;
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
predicative; `_displaced` and `_postposed` are attributive fallbacks for parser slips on verse, and `_nearby` is the last resort that
ignores the parse and takes the closest agreeing noun. `compatible()` checks agreement over all dictionary `readings`
(passed in by the analyzer as a callable) and falls back to tagger features. Participles (PRT) are handled like adjectives. Inferred links
(predicative, fallbacks) require gender/number agreement via `agrees()` so adverbs mis-tagged as short adjectives are
not attached. Name handling: `map_tokens_to_spans` is the single linear token→span pass shared with the analyzer;
`_trim_name` drops adjectives NER swallowed at a span's edge; person-like spans (PER, or animate PROPNs whatever the
NER type) are merged by `_canonical_names` only when a name has exactly one longer superset, and a span-less animate
PROPN joins a name if exactly one known name contains its lemma. Entities are classified `person` / `object` /
`pronoun` and everything is sorted with `sort_key` (alphabetical, Cyrillic-aware). An adjective reached through a
resolved pronoun carries `via="pronoun"` and the pronoun occurrence `pronoun=True`.

**`text_analysis/predication.py`** — `collect_predication(tokens, sentences, lines)` classifies every predicate
token (`finite`, `infinitive`, `participle`, `gerund`, `nominal`, `nominative`; the last two come from `_NominalPredicates`, one instance per sentence, which treats the
parse only as a source of candidates and decides by clause: `clause`/`segment` split the sentence at punctuation, a
clause with a full verb has no nominal predicate, and prepositions, dictionary cases and dashes do the rest), counts
nominalisations by suffix (`NOMINALIZATION_SUFFIXES`, deverbal only, ё folded) and sorts finite verbs by lemma
into `STATE_VERBS` / `PERCEPTION_VERBS` / action. Per-unit counts go by verse line (verse) and by sentence
(always); a VERB without `VerbForm` counts as finite because dictionary-retagged verbs carry no verb features.
Densities are per 100 word tokens and keep the names of the Balmont corpus study they were taken from.

**Quality gate**: `tests/gold/*.json` are annotated texts; `tests/test_gold.py` fails if `evaluate.py`'s total link
F1 drops below `tests/gold/baseline.json`. When a rule change is a deliberate improvement, add or fix gold links,
then run `evaluate.py --update-baseline` and commit the baseline with the change. `tests/gold/corpus/` holds real
poems and prose annotated by surface form for links, finite verbs and nominal predicates, gated per file and task; tune only on
`*_dev.json`, never on `*_test.json`, and use `evaluate.py --details` to see the errors.

**`templates/index.html`** — the whole frontend: vanilla JS that POSTs the form to `/api/analyze` and renders
collapsible, lazily built panels (token table with search/POS filter and paged rendering for long texts, frequency
lists, entity cards with in-sentence highlighting by offsets). `POS_LABELS` is injected from the analyzer module.

## Testing conventions

Tests run the real Natasha models on short Russian fixtures (no mocking), so they assert on linguistic behaviour
(«старый профессор» → attributive link). When fixing a parser/tagger slip, add the offending phrase as a test case;
`tests/test_adjectives.py` shows the pattern, including building `Token` objects by hand for unit-level checks of
`agrees` and `collect_adjectives`.

## Possible next steps (not started; ideas from a corpus study of Balmont's «безглагольность»)

Stage 3 was built so that these can be added without new data: every predicate token is already typed, verse
lines carry `line_id`, and per-line/per-sentence counts exist in `Predication`.

**Option A — event modes and their transitions** (per verse line; per sentence for prose). Assign one of five modes
with ordered rules on the existing predicate kinds: «Действие» (a finite action verb) → «Наблюдение» (finite verbs
present, all perception) → «Состояние» (a state verb, a copula or a nominal predicate with a subject, e.g. «Ночь
тиха», «Я — один») → «Номинализация» (no finite verb, but a deverbal noun, participle or gerund) → «Изображение»
(everything else without a verb: bare nominatives, noun/adjective chains). Keep the counts the rule used so the UI
can explain the label. Over the mode sequence compute mode shares, runs and the longest run, a 5×5 transition matrix
(counts and row shares), the self-transition share («fixation of the image» vs «pulsation») and the migration
direction (image→action minus action→image). Pure Python. UI: colour the left edge of each `.line` by mode (five
new CSS vars next to `--NOUN…--CONV`), a one-cell-per-line mode strip above the «Событийность» panel, a shaded
transition matrix drawn like the sentence-length histogram, a mode filter in the tagged view, a «Режим» column in
`predication.csv`. Do not copy the corpus study's scorer: it made every verb-free line «Изображение».

**Option B — comparison and reference profiles.** Accept several files per request (`request.files.getlist`) and
render a side-by-side table of stage 3 densities and mode shares; ship reference numbers for Fet, Tyutchev, Balmont,
Blok and the 11 symbolists (from the PoeTree.ru corpus) as a JSON next to the text, clearly labelled as computed
with a different tagger, or better recompute them with this pipeline via a one-off script under `scripts/`.

**Option C — writer-facing diagnostics** (from the study's «как писать безглагольную прозу» rules): flag static
stretches where consecutive verb-free lines add no new noun/adjective lemmas («плотность события»), mark «всплески
действия» (a finite action verb after ≥ N verb-free lines), report how often the mode changes (alternation
предмет → состояние → восприятие → действие). Markers go on the mode strip from option A.

**Option D — quality gate for stage 3.** (Finite verbs and nominal predicates are done, see
`tests/gold/corpus/`; modes are not.) Extend the gold format with an optional `lines: [{line, mode, finite,
nominal}]` block and give `evaluate.py` a second task (`--task predication`) with its own baseline key; start with
the poems the study hand-counted (Fet «Шёпот, робкое дыханье» 0 finite verbs, Balmont «Безглагольность» 14, Blok
«Ночь, улица, фонарь, аптека» 5, Khlebnikov «Заклятие смехом» 10).

Known stage 3 limits to keep in mind: «уходящие дали» is parsed as a verb; the action/state/perception lists are
lexical, so metaphorical motion («луга убегают») counts as action.
