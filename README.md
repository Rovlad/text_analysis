# Анализ русского текста / Russian text analysis

Stage 1: paste a text or upload a `.txt` file, get a part-of-speech tag for every
word plus summary statistics (how many nouns, verbs, adjectives, … the text contains).

## Stack

* **Backend:** Python 3.12+, [Natasha](https://github.com/natasha/natasha)
  (razdel tokenizer, slovnet morphology / syntax models, pymorphy2 lemmatizer).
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
```

## API

`POST /api/analyze` accepts either `multipart/form-data` (`text` field or a `file`
upload, UTF-8 or Windows-1251) or JSON `{"text": "..."}` and returns:

```json
{
  "text": "…",
  "sentences": [{"id": 1, "text": "…", "start": 0, "stop": 45}],
  "tokens": [{"id": "1_1", "sent_id": 1, "text": "Старый", "start": 0, "stop": 6,
              "pos": "ADJ", "pos_label": "прилагательное", "lemma": "старый",
              "feats": {"Case": "Nom", "Gender": "Masc", "Number": "Sing"},
              "head_id": "1_2", "rel": "amod"}],
  "stats": {"total_tokens": 20, "word_tokens": 18, "sentences": 2, "unique_lemmas": 16,
            "pos_counts": [{"pos": "NOUN", "label": "существительное", "count": 5, "share": 27.8}]}
}
```

Tags follow [Universal Dependencies](https://universaldependencies.org/u/pos/).
Each token already carries its syntactic head (`head_id`) and relation (`rel`), so
later stages (e.g. "all adjectives describing a given person or object") can be
built from the same output.

## Layout

```
app.py                  Flask routes
text_analysis/          analysis library (framework-independent)
  analyzer.py           Natasha pipeline, Token/Stats dataclasses
templates/index.html    UI
static/style.css
tests/
```

## Notes

* `setuptools<80` is pinned because pymorphy2 (Natasha's lemmatizer) still imports
  `pkg_resources`, which setuptools removed in 80.0.
* Natasha's models are trained on news text; quality on poetry or heavy dialect drops.
