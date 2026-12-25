"""Flask front end for the Russian text analyser: analysis, exports, saved results and the assistant."""
from __future__ import annotations

import json
import logging
import os
import sqlite3
from pathlib import Path

from flask import Flask, Response, jsonify, render_template, request

import assistant
from history import History, clean_title
from text_analysis import POS_LABELS, TEXT_FORMS, get_analyzer

MAX_UPLOAD_BYTES = 2 * 1024 * 1024  # 2 MB of plain text is ~1M characters
MAX_TEXT_CHARS = 500_000

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
app.config["HISTORY_DB"] = os.environ.get("HISTORY_DB") or Path(__file__).parent / "data" / "history.db"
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


@app.get("/history")
def history_page():
    return render_template("history.html")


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

    resolve_pronouns = _flag("resolve_pronouns")
    result = get_analyzer().analyze(text, resolve_pronouns=resolve_pronouns, form=form).to_dict()
    upload = request.files.get("file")
    title = Path(upload.filename).stem if upload is not None and upload.filename else ""
    try:
        saved = _history().save(result, form, resolve_pronouns, title)
    except (sqlite3.Error, OSError):   # a full disk must not cost the user the analysis itself
        app.logger.exception("could not save the analysis")
        saved = None
    return jsonify({**result, "analysis": saved})


def _history() -> History:
    return History(app.config["HISTORY_DB"])


def _not_found():
    return jsonify(error="Запись не найдена: возможно, она удалена."), 404


@app.get("/api/analyses")
def list_analyses():
    limit = request.args.get("limit", 50, type=int)
    offset = request.args.get("offset", 0, type=int)
    return jsonify(_history().list(request.args.get("q", ""), min(max(limit, 1), 200), max(offset, 0)))


@app.get("/api/analyses/<int:id_>")
def get_analysis(id_: int):
    found = _history().get(id_)
    if found is None:
        return _not_found()
    meta, result = found
    return jsonify({**result, "analysis": meta})


@app.patch("/api/analyses/<int:id_>")
def rename_analysis(id_: int):
    body = request.get_json(silent=True)
    title = body.get("title") if isinstance(body, dict) else None
    if not isinstance(title, str) or not clean_title(title):
        return jsonify(error="Введите название."), 400
    meta = _history().rename(id_, title)
    return jsonify(meta) if meta else _not_found()


@app.delete("/api/analyses/<int:id_>")
def delete_analysis(id_: int):
    return jsonify(deleted=id_) if _history().delete(id_) else _not_found()


@app.post("/api/analyses/<int:id_>/ask")
def ask_assistant(id_: int):
    """Answer a question about a saved analysis as a stream of JSON lines (see assistant.ask)."""
    # Only a JSON body is read: another website cannot send one here without the browser asking
    # first (CORS), so it cannot spend the user's API credit.
    body = request.get_json(silent=True)
    question = body.get("question") if isinstance(body, dict) else None
    if not isinstance(question, str) or not question.strip():
        return jsonify(error="Введите вопрос."), 400
    if len(question) > assistant.MAX_QUESTION_CHARS:
        return jsonify(error=f"Вопрос слишком длинный (максимум {assistant.MAX_QUESTION_CHARS} символов)."), 400
    try:
        history = assistant.clean_history(body.get("history", []))
    except ValueError:
        return jsonify(error="Неверная история беседы."), 400
    found = _history().get(id_)
    if found is None:
        return _not_found()
    meta, result = found
    events = assistant.ask(assistant.Analysis(result, meta["title"]), question.strip(), history)
    return Response((json.dumps(e, ensure_ascii=False) + "\n" for e in events), mimetype="application/x-ndjson",
                    headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


@app.errorhandler(sqlite3.Error)
def history_unavailable(_exc):
    app.logger.exception("history database error")
    return jsonify(error="Не удалось открыть историю анализов."), 500


@app.errorhandler(413)
def too_large(_exc):
    return jsonify(error="Файл слишком большой (максимум 2 МБ)."), 413


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    get_analyzer()  # load models before serving the first request
    app.run(debug=True, port=int(os.environ.get("PORT", 5001)))
