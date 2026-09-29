"""Flask front end for the Russian text analyser (stage 1: POS tagging + stats)."""
from __future__ import annotations

import os

from flask import Flask, jsonify, render_template, request

from text_analysis import POS_LABELS, TEXT_FORMS, get_analyzer

MAX_UPLOAD_BYTES = 2 * 1024 * 1024  # 2 MB of plain text is ~1M characters
MAX_TEXT_CHARS = 500_000

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
# Responses for long texts run to megabytes: send raw UTF-8 instead of \uXXXX escapes
# (three times smaller for Cyrillic) and never pretty-print, even in debug mode.
app.json.ensure_ascii = False
app.json.compact = True


def _decode_upload(raw: bytes) -> str:
    """Decode an uploaded .txt file; Russian texts are commonly UTF-8 or Windows-1251."""
    for encoding in ("utf-8-sig", "cp1251"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError("Не удалось прочитать файл: ожидается кодировка UTF-8 или Windows-1251.")


def _extract_text() -> str:
    upload = request.files.get("file")
    if upload is not None and upload.filename:
        return _decode_upload(upload.read())
    return (request.form.get("text") or (request.get_json(silent=True) or {}).get("text") or "")


def _flag(name: str, default: bool = True) -> bool:
    """A boolean option from the form or the JSON body ("0", "false", "off" turn it off)."""
    value = request.form.get(name)
    if value is None:
        value = (request.get_json(silent=True) or {}).get(name)
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() not in ("0", "false", "no", "off", "")


def _option(name: str, default: str) -> str:
    """A string option from the form or the JSON body."""
    value = request.form.get(name)
    if value is None:
        value = (request.get_json(silent=True) or {}).get(name)
    return default if value is None else str(value).strip().lower()


@app.get("/")
def index():
    return render_template("index.html", pos_labels=POS_LABELS)


@app.get("/about")
def about():
    return render_template("about.html")


@app.post("/api/analyze")
def analyze():
    try:
        text = _extract_text()
    except ValueError as exc:
        return jsonify(error=str(exc)), 400

    text = text.strip()
    if not text:
        return jsonify(error="Введите текст или загрузите файл .txt."), 400
    if len(text) > MAX_TEXT_CHARS:
        return jsonify(error=f"Текст слишком длинный (максимум {MAX_TEXT_CHARS} символов)."), 400

    form = _option("form", "auto")
    if form not in TEXT_FORMS:
        return jsonify(error="Форма текста должна быть auto, verse или prose."), 400

    result = get_analyzer().analyze(text, resolve_pronouns=_flag("resolve_pronouns"), form=form)
    return jsonify(result.to_dict())


@app.errorhandler(413)
def too_large(_exc):
    return jsonify(error="Файл слишком большой (максимум 2 МБ)."), 413


if __name__ == "__main__":
    get_analyzer()  # load models before serving the first request
    app.run(debug=True, port=int(os.environ.get("PORT", 5001)))
