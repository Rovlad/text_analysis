"""Saved analyses: a small SQLite store behind the web app.

One row per combination of text and options, so repeating an analysis refreshes its
row instead of adding another. The full API response is kept compressed next to the
version of the analyser that produced it. Independent of Flask and of Natasha.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import zlib
from contextlib import closing
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Any

MAX_TITLE_CHARS = 120
SCHEMA_VERSION = 1
SCHEMA = """
CREATE TABLE analyses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    key TEXT NOT NULL UNIQUE,            -- digest of the text and the options
    title TEXT NOT NULL,
    text TEXT NOT NULL,
    form_option TEXT NOT NULL,           -- auto / verse / prose, as requested
    resolve_pronouns INTEGER NOT NULL,
    form TEXT NOT NULL,                  -- verse / prose, as analysed
    words INTEGER NOT NULL,
    analyzer_version TEXT NOT NULL,
    created_at TEXT NOT NULL,            -- UTC, ISO 8601
    updated_at TEXT NOT NULL,
    result BLOB NOT NULL                 -- zlib-compressed JSON of the API response
);
CREATE INDEX analyses_updated ON analyses (updated_at DESC);
"""
_META = "id, title, form_option, resolve_pronouns, form, words, analyzer_version, created_at, updated_at"


def _analyzer_version() -> str:
    """Digest of the analyser's source and of Natasha's version. It changes with any
    edit to the package, so a rule change can never be forgotten."""
    digest = hashlib.sha256(version("natasha").encode())
    for path in sorted((Path(__file__).parent / "text_analysis").glob("*.py")):
        digest.update(path.read_bytes())
    return digest.hexdigest()[:10]


ANALYZER_VERSION = _analyzer_version()


def _fold(s: str) -> str:
    return s.lower().replace("ё", "е")


def clean_title(title: str) -> str:
    title = " ".join(title.split())
    return title if len(title) <= MAX_TITLE_CHARS else title[:MAX_TITLE_CHARS - 1].rstrip() + "…"


class History:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.path, timeout=10)
        try:
            db.row_factory = sqlite3.Row
            # SQLite's own LIKE and lower() know only Latin letters
            db.create_function("fold", 1, _fold, deterministic=True)
            if db.execute("PRAGMA user_version").fetchone()[0] == 0:
                with db:
                    db.execute("BEGIN IMMEDIATE")   # two first requests may race to create the table
                    if db.execute("PRAGMA user_version").fetchone()[0] == 0:
                        for statement in SCHEMA.split(";\n"):
                            db.execute(statement)
                        db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        except BaseException:
            db.close()
            raise
        return db

    @staticmethod
    def _meta(row: sqlite3.Row) -> dict[str, Any]:
        meta = {k: row[k] for k in _META.split(", ")}
        meta["resolve_pronouns"] = bool(meta["resolve_pronouns"])
        meta["outdated"] = meta["analyzer_version"] != ANALYZER_VERSION
        return meta

    def save(self, result: dict[str, Any], form_option: str, resolve_pronouns: bool,
             title: str = "") -> dict[str, Any]:
        """Store an API response and return its metadata. A row for the same text and
        options is refreshed; it keeps its id, its title and its creation time."""
        text = result["text"]
        key = hashlib.sha256(f"{form_option}\n{int(resolve_pronouns)}\n{text}".encode()).hexdigest()
        title = clean_title(title) or clean_title(text.strip().split("\n", 1)[0])
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        blob = zlib.compress(json.dumps(result, ensure_ascii=False, separators=(",", ":")).encode())
        with closing(self._connect()) as db, db:
            db.execute(
                "INSERT INTO analyses (key, title, text, form_option, resolve_pronouns, form, words,"
                " analyzer_version, created_at, updated_at, result) VALUES (?,?,?,?,?,?,?,?,?,?,?)"
                " ON CONFLICT (key) DO UPDATE SET form = excluded.form, words = excluded.words,"
                " analyzer_version = excluded.analyzer_version, updated_at = excluded.updated_at,"
                " result = excluded.result",
                (key, title, text, form_option, int(resolve_pronouns), result["form"],
                 result["stats"]["word_tokens"], ANALYZER_VERSION, now, now, blob),
            )
            return self._meta(db.execute(f"SELECT {_META} FROM analyses WHERE key = ?", (key,)).fetchone())

    def list(self, query: str = "", limit: int = 50, offset: int = 0) -> dict[str, Any]:
        """Metadata of saved analyses, latest first; ``query`` searches titles and texts."""
        where, args = "", []
        if query.strip():
            where = "WHERE instr(fold(title), ?) OR instr(fold(text), ?)"
            args = [_fold(query.strip())] * 2
        with closing(self._connect()) as db:
            total = db.execute(f"SELECT count(*) FROM analyses {where}", args).fetchone()[0]
            rows = db.execute(
                f"SELECT {_META} FROM analyses {where} ORDER BY updated_at DESC, id DESC LIMIT ? OFFSET ?",
                [*args, limit, offset]).fetchall()
        return {"total": total, "analyses": [self._meta(r) for r in rows]}

    def get(self, id_: int) -> tuple[dict[str, Any], dict[str, Any]] | None:
        """(metadata, API response) of one analysis."""
        with closing(self._connect()) as db:
            row = db.execute(f"SELECT {_META}, result FROM analyses WHERE id = ?", (id_,)).fetchone()
        return (self._meta(row), json.loads(zlib.decompress(row["result"]))) if row else None

    def rename(self, id_: int, title: str) -> dict[str, Any] | None:
        with closing(self._connect()) as db, db:
            db.execute("UPDATE analyses SET title = ? WHERE id = ?", (clean_title(title), id_))
            row = db.execute(f"SELECT {_META} FROM analyses WHERE id = ?", (id_,)).fetchone()
        return self._meta(row) if row else None

    def delete(self, id_: int) -> bool:
        with closing(self._connect()) as db, db:
            return db.execute("DELETE FROM analyses WHERE id = ?", (id_,)).rowcount > 0
