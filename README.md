# Анализ русского текста / Russian text analysis

Paste a text or upload a `.txt` file and get:

* **Stage 1** – a part-of-speech tag for every word plus summary statistics
  (how many nouns, verbs, adjectives, … the text contains), and the length of
  every sentence in words with its distribution (min, max, mean, median and a
  histogram); punctuation and symbols are tokens but never words. Verse is told
  from prose by its layout (short lines that mostly do not end a sentence; can be
  forced), and verse gets numbered lines and stanzas, with a line number on every
  word;
* the ten most frequent nouns, verbs, adjectives, adverbs, participles and
  gerunds (причастия, деепричастия), counted by lemma;
* **Stage 2** – for every person or object mentioned, the adjectives that
  describe it, collected from attributive («старый профессор»), coordinated
  («старый и мудрый профессор»), predicative («профессор был старым») and
  controlled («профессор казался усталым», «считал книгу важной») constructions.
  Persons are recognised by named-entity spans (PER) or the `Animacy=Anim`
  feature; name variants («Иван Петров» / «Петров») are merged; adjectives at
  «он», «она», «они» and «который» are attributed to the noun the pronoun refers
  to (rule-based, switchable), other pronouns are listed separately;
* **Stage 3** – the predication profile («событийность»): how the text expresses
  its predicates (finite verbs, infinitives, participles, gerunds, nominal predicates
  «профессор был усталым» / «ночь тиха» / «я — один», bare nominatives «Ночь. Улица.
  Фонарь.»), deverbal nouns («колыханье», «молчание»), finite verbs sorted into
  action / state / perception by lemma, and, for verse, the lines without a finite
  verb and the longest run of them (for prose, the sentences without one);
* **download** the entity/adjective table, the token table, the sentence, verse line
  and predication tables (CSV, UTF-8 with BOM) or the full JSON.

* **History** – every analysis is saved locally and can be reopened, searched, renamed
  and deleted at `/history`.
* **Assistant** (optional) – answers questions about a saved analysis in plain words, citing the
  lines or sentences it relies on. It uses the paid Claude API; everything else works offline.

## Stack

* **Backend:** Python 3.12+, [Natasha](https://github.com/natasha/natasha)
  (razdel tokenizer, slovnet morphology / syntax models, pymorphy2 lemmatizer).
* **Storage:** SQLite, one file (`data/history.db`, not in git; `HISTORY_DB` overrides the path).
* **Frontend:** Flask + one HTML template with vanilla JS (`templates/index.html`).

## Run

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python app.py
```

Open <http://127.0.0.1:5001>. The first start loads the models (~0.5 s, ~200 MB RAM).

## Tests

```bash
.venv/bin/python -m pytest
.venv/bin/python evaluate.py          # precision/recall of adjective links on tests/gold/
```

`tests/gold/*.json` hold short annotated texts (`links`: adjective lemma, entity
key, sentence number; optional `entities` expectations). `tests/test_gold.py`
fails when the total F1 drops below `tests/gold/baseline.json`; after an accepted
change run `evaluate.py --update-baseline`.

`tests/gold/corpus/` holds real texts (34 poems by Blok, three prose passages) annotated
by hand for adjective links, finite verbs and nominal predicates (with bare nominatives),
and gated the same way. `evaluate.py --details` lists every error. Rules are tuned on
`*_dev.json`; `*_test.json` is only for checking them. Current scores (precision / recall):

| | adjective links | finite verbs | nominal predicates |
|---|---|---|---|
| `blok_dev` (18 poems) | 0.91 / 0.85 | 0.99 / 0.98 | 0.93 / 0.83 |
| `blok_test` (8 poems) | 0.90 / 0.84 | 1.00 / 0.93 | 0.73 / 0.86 |
| `blok2_test` (8 poems) | 0.90 / 0.80 | 0.95 / 0.98 | 0.87 / 0.80 |
| `prose_test` (3 passages) | 0.93 / 0.87 | 0.96 / 1.00 | 0.60 / 0.60 (5 cases) |

In a random sample over the whole Blok collection, with its titles, dates and fragments,
about two thirds of the reported nominal predicates were right. Pronoun resolution and verb classes are not measured there.

## API

`POST /api/analyze` accepts either `multipart/form-data` (`text` field or a `file`
upload, UTF-8 or Windows-1251) or JSON `{"text": "..."}`, plus an optional
`resolve_pronouns` flag (`0`/`false` switches pronoun coreference off) and an
optional `form` (`auto`, the default, `verse` or `prose`), and returns:

```json
{
  "text": "…",
  "form": "prose",
  "sentences": [{"id": 1, "text": "…", "start": 0, "stop": 45, "words": 8}],
  "lines": [],
  "tokens": [{"id": "1_1", "sent_id": 1, "line_id": null, "text": "Старый", "start": 0, "stop": 6,
              "pos": "ADJ", "ud_pos": "ADJ", "lemma": "старый",
              "feats": {"Case": "Nom", "Gender": "Masc", "Number": "Sing"},
              "head_id": "1_2", "rel": "amod"}],
  "spans": [{"start": 0, "stop": 11, "type": "PER", "text": "Иван Петров", "normal": "Иван Петров"}],
  "stats": {"total_tokens": 20, "word_tokens": 18, "sentences": 2, "unique_lemmas": 16,
            "pos_counts": [{"pos": "NOUN", "label": "существительное", "count": 5, "share": 27.8}],
            "top_words": [{"key": "noun", "label": "существительные", "total": 5,
                           "words": [{"word": "профессор", "count": 2}]}],
            "sentence_lengths": {"count": 2, "min": 8, "max": 10, "mean": 9.0, "median": 9.0,
                                 "lengths": [{"words": 8, "count": 1}, {"words": 10, "count": 1}],
                                 "histogram": [{"from": 1, "to": 5, "label": "1–5", "count": 0, "share": 0.0},
                                               {"from": 6, "to": 10, "label": "6–10", "count": 2, "share": 100.0}]},
            "lines": 0, "stanzas": 0},
  "entities": [{"key": "профессор", "label": "профессор", "kind": "person", "kind_label": "лицо",
                "ner": null, "mentions": 2, "adjective_count": 2,
                "pronoun_mentions": 1,
                "adjectives": [{"lemma": "старый", "count": 1,
                                "mentions": [{"lemma": "старый", "text": "Старый", "token_id": "1_1",
                                              "sent_id": 1, "relation": "attributive",
                                              "target_text": "профессор", "target_id": "1_2",
                                              "start": 0, "stop": 6, "via": null}]}],
                "occurrences": [{"id": "1_2", "text": "профессор", "sent_id": 1, "start": 7, "stop": 16, "pronoun": false},
                                {"id": "2_1", "text": "Он", "sent_id": 2, "start": 46, "stop": 48, "pronoun": true}]}]
}
```

`form` is `"verse"` or `"prose"`. For verse, `lines` lists every non-empty source line
(`{"id": 1, "stanza": 1, "text": "…", "start": 0, "stop": 28, "words": 4}`; a blank line
starts a new stanza), every token carries the `line_id` of its line, and `stats.lines`
/ `stats.stanzas` count them; for prose `lines` is empty and `line_id` is `null`.
`predication` (stage 3) has the shape

```json
{"words": 105,
 "kinds": [{"kind": "finite", "label": "личный глагол", "count": 15, "share": 14.3}, "…"],
 "nominalizations": 1, "nominalization_words": [{"word": "утомление", "count": 1}],
 "densities": {"verb_density": 16.2, "finite_density": 14.3, "nonfinite_density": 1.9,
               "nominal_predicate_density": 7.6, "nominalization_density": 1.0, "noun_adj_share": 50.5},
 "verb_classes": [{"key": "action", "label": "действие", "count": 13, "share": 86.7,
                   "words": [{"word": "плакать", "count": 3}]}, "…"],
 "sentences": [{"id": 1, "words": 21, "finite": 2, "nonfinite": 1, "nominal": 0, "verb_free": false}],
 "lines": ["… the same per verse line; empty for prose"],
 "verb_free_sentences": 0, "verb_free_lines": 8, "verb_free_line_ratio": 40.0, "longest_verb_free_run": 3,
 "mentions": [{"token_id": "1_1", "text": "Есть", "lemma": "быть", "kind": "finite", "verb_class": "state",
               "sent_id": 1, "line_id": 1, "start": 0, "stop": 4}]}
```

`kinds` are `finite`, `infinitive`, `participle`, `gerund`, `nominal` (a word with a
copula or a subject of its own, a short form or an impersonal word) and `nominative`
(a bare noun in a stretch without any predicate); shares and densities are per 100 word tokens, `verb_classes` shares are
per finite verb. Mentions and occurrences refer to sentences by `sent_id` and to the text by character
offsets; a mention with `"via": "pronoun"` was attached through a pronoun, whose
occurrence is listed with `"pronoun": true`. The JSON is compact UTF-8. Labels for tags are served with the page
(`POS_LABELS` in `text_analysis/analyzer.py`).

### Saved analyses

`POST /api/analyze` also stores its result and adds `analysis` to the response:

```json
{"id": 7, "title": "Старый профессор…", "form_option": "auto", "resolve_pronouns": true, "form": "prose",
 "words": 18, "analyzer_version": "3f2a91c0de", "created_at": "2026-01-05T10:00:00+00:00",
 "updated_at": "2026-01-05T10:00:00+00:00", "outdated": false}
```

(`null` if it could not be saved). There is one record per text and options: repeating an
analysis refreshes it and keeps its id and title. `outdated` means that the code in
`text_analysis/` or the Natasha version has changed since.

| | |
|---|---|
| `GET /api/analyses?q=&limit=50&offset=0` | `{"total": n, "analyses": [metadata]}`, latest first; `q` searches titles and texts |
| `GET /api/analyses/<id>` | the full stored response, with `analysis` |
| `PATCH /api/analyses/<id>` | rename: `{"title": "…"}` |
| `DELETE /api/analyses/<id>` | delete |

There are no accounts: anyone who can reach the server can read and delete the history
and ask the assistant questions at your expense.

### Assistant

The assistant needs a Claude Console account with credits. Set up access once, then restart the app:

```bash
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

A question sends to Anthropic the summary of the analysis, the text (whole up to 40,000 characters;
of a longer one the beginning, plus whatever the assistant looks up) and the conversation so far.
Nothing is sent until a question is asked. The model is `MODEL` in `assistant.py`; Anthropic
requires 30-day data retention for it.

`POST /api/analyses/<id>/ask` takes JSON `{"question": "…", "history": [{"role": "user", "content": "…"},
{"role": "assistant", "content": "…"}]}` and streams JSON lines: `{"type": "text", "text": "…"}`,
`{"type": "tool", "name": "…"}` when it looks something up, and at the end `{"type": "done"}` or
`{"type": "error", "error": "…"}`. `[[12]]` in the text refers to verse line 12, or sentence 12 of
prose. The server keeps no conversation. Token usage is written to the server log.

Tags follow [Universal Dependencies](https://universaldependencies.org/u/pos/), with
two derived tags for classes that UD folds into VERB/ADJ: `PRT` (причастие, from
`VerbForm=Part` or a dictionary participle reading of an ADJ-tagged word) and `CONV`
(деепричастие, from `VerbForm=Conv`). The tagger's original tag is kept in `ud_pos`.
Each token carries its syntactic head (`head_id`), relation (`rel`) and named-entity
type (`ner`); `entities` is derived from these in `text_analysis/adjectives.py`.

## Layout

```
app.py                  Flask routes
history.py              saved analyses (SQLite)
assistant.py            explains a saved analysis through the Claude API
text_analysis/          analysis library (framework-independent)
  analyzer.py           Natasha pipeline, Token/Span/Stats dataclasses
  adjectives.py         stage 2: adjective -> noun linking over the dependency tree
  predication.py        stage 3: predicate types, verb classes, verb-free lines
evaluate.py             accuracy on the annotated texts in tests/gold/
templates/index.html    UI
templates/history.html  saved analyses, served at /history
templates/about.html    «О программе»: what the app does, served at /about
static/style.css
tests/
```

## Notes

* `setuptools<80` is pinned because pymorphy2 (Natasha's lemmatizer) still imports
  `pkg_resources`, which setuptools removed in 80.0.
* Natasha's models are trained on news text; quality on poetry or heavy dialect drops.
* A blank line always ends a sentence, so a heading without a period («Глава 2»)
  or a stanza break is never merged into the sentence that follows. Single line
  breaks are not boundaries (verse sentences span lines).
* Pronoun coreference is rule-based: «он/она/оно/они» take the best earlier
  mention within two sentences that agrees in gender and number, preferring the
  same sentence, subjects, persons (objects for «оно») and a noun already referred
  to in that sentence; «который» takes the noun its clause modifies. First- and
  second-person pronouns, a pronoun with no earlier antecedent, and cataphora are
  never resolved. With two same-gender persons in range the most recent subject
  wins, which is the main known source of errors; the «Учитывать местоимения»
  checkbox (API: `resolve_pronouns=0`) switches resolution off. Words such as
  «сам», «такой», «весь» are never reported as adjectives.
* Verse or prose is decided by layout alone (`detect_form`): a text is verse when it
  has at least three non-empty lines, the median line has at most nine words and at
  least 40 % of the lines do not end in `.!?…` (closing quotes and brackets are
  ignored). Prose paragraphs end their lines with sentence punctuation, hard-wrapped
  prose has long lines, and dialogue in short lines punctuates each of them, so all
  three stay prose. A poem whose every line ends in a period is the one case that
  needs the «Форма текста» control (API: `form=verse`); `form=prose` drops the lines.
* Predication (stage 3) is grammar-only: a finite verb is a VERB/AUX that is not an
  infinitive (a verb the dictionary correction retagged, «Чернеет» with adjective
  features or «Войди» taken for a name, has no `VerbForm` and counts as finite);
  a nominal predicate is a non-verb with a copula or a subject («профессор был усталым»,
  «Россия – Сфинкс»), a short form («Как бледен месяц») or an impersonal word («Тепло и
  темно», «Не надо свечки»), in a clause that has no verb besides a copula; coordinated
  adjectives count one by one. A bare nominative is the first nominative noun of a
  stretch between strong punctuation marks that has neither verb nor nominal predicate,
  so in «У меня – ручки» it is «ручки». Prepositional phrases count only after their
  subject or with a copula («муж был в связи»), oblique cases never. Verb classes come from two lemma lists (`STATE_VERBS`,
  `PERCEPTION_VERBS` in `text_analysis/predication.py`), everything else is action.
  Nominalisations are nouns in -ние/-нье/-тие/-тье of five letters or more minus a
  short stop list; -ость/-ство are left out as quality nouns. Parser slips remain
  («уходящие дали» is read as a verb), so treat the counts as an approximation.
* Poetry and lyrics: a capital letter at the start of a verse line that does not
  begin a sentence («Спала зелёная вода, / Когда…») misleads the news-trained
  parser, so the analyser lowercases such letters before parsing. A word with a
  plausible name reading in the dictionary keeps its capital, including names
  that are also common nouns («Вера», «Роман», «Волков»); all-caps words are left
  alone, and a blank line counts as a sentence boundary, so prose after a heading
  («Глава 1») is untouched. Reported tokens and offsets always refer to the
  original text; pass `normalize_verse=False` to `analyze()` to disable this.
* Predicative links («профессор был старым») are inferred rather than given by the
  parser, so they require number and gender agreement between adjective and noun;
  this keeps adverbs that the tagger marks as short adjectives («ходили важно»)
  from being attached to the subject.
* Further corrections for parser and tagger slips on verse: a full-form
  adjective standing right after a noun and agreeing with it («бухте сонной») is
  linked to that noun even if the parser attached it elsewhere; an adjective the
  parser took for a noun argument of the verb is linked to the one noun under
  the same verb that agrees with it in gender, number and case («Последний
  отдали сигнал»); a word tagged NOUN/ADJ/VERB that the dictionary knows
  only under a different one of those tags («кильватерной», «синее», «нож») is
  retagged; and a capitalised word next to a name that the tagger took for part
  of it («Усталый Петров») becomes an adjective when the dictionary knows it only
  as one.
* Verb forms are checked against the dictionary: when it allows only one, it overrides
  the tagger («дрожа» is a gerund, «потревожу» is finite, «бы» and «угрюмо» are not
  verbs). A noun tagged as a particle or adverb («тени», «сумерки») is corrected too.
* When the parse gives an adjective no noun, or one it cannot agree with, the nearest
  agreeing noun is used: up to five tokens away with only modifiers in between
  («неровной, скользкою стезей»), or for a short form the nearest nominative within four
  («Глаза бездонны»). Agreement is checked on all dictionary readings of both words,
  because the tagger's case and number are often wrong on verse.
* Name merging: a name whose words are all contained in exactly one longer name
  («Петров» → «Иван Петров») is grouped with it, whatever entity type the tagger
  gave that particular mention; adjectives the tagger swallowed into a name
  («Старый Петров») are trimmed off it; a proper noun that NER missed is grouped
  by its lemma when only one known name contains it. A bare name that fits
  several people («Иван» with «Иван Петров» and «Иван Сидоров») stays a separate
  entity rather than being guessed.
* A substantivised adjective used as a noun («старый больной») can be the target
  of an adjective; numbers the tagger labels as adjectives («Глава 1») are ignored.
* Entity cards and their adjectives are listed alphabetically.
* Participles count as descriptions wherever they modify a noun or are predicated of it
  («забытый колос», «ведро, привязанное к задку», «окно было открыто»), and are reported in their
  masculine nominative form («потрёпанный») rather than the verb infinitive.
