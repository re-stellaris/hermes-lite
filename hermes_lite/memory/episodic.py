"""Episodic memory: message history in SQLite with zero-LLM FTS5 retrieval.

Design notes
------------
* **Retrieval is pure SQL.** ``search()`` never calls a model: it returns the
  stored original text around the hit plus a little session context. Summarising
  with an LLM would add latency, cost, and a fresh injection surface for no gain.
* **Chinese needs trigram or bigrams.** A tokenizer that splits CJK text into
  single characters shreds phrases. We prefer FTS5's ``trigram`` tokenizer
  (Python 3.13 ships SQLite 3.50); if it is missing we fall back to
  ``unicode61`` plus a hand-built bigram column. Finally, a ``LIKE`` scan
  catches queries shorter than one trigram (e.g. two Chinese characters) and
  exotic punctuation.
* **One connection, one lock.** SQLite objects are opened with
  ``check_same_thread=False`` and guarded by an ``RLock`` so background work can
  append while the main loop searches.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..errors import MemoryError_

_SCHEMA_MESSAGES = """
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    turn INTEGER NOT NULL DEFAULT 0,
    ts TEXT NOT NULL,
    meta TEXT NOT NULL DEFAULT '{}'
)
"""

_SCHEMA_FTS_TRIGRAM = """
CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts
USING fts5(content, tokenize='trigram')
"""

# Fallback: keep the original text for unicode61 word matching and a separate
# space-separated bigram column for CJK phrases.
_SCHEMA_FTS_BIGRAM = """
CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts
USING fts5(content, tokens, tokenize='unicode61')
"""

_SNIPPET_RADIUS = 120
_MAX_CONTEXT_MESSAGE_CHARS = 400


@dataclass
class SearchHit:
    """One retrieved message plus the context segments shown to the model."""

    id: int
    session_id: str
    role: str
    ts: str
    score: float
    snippet: str
    segments: list[str]


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _bigrams(text: str) -> list[str]:
    """Return overlapping character bigrams, ignoring whitespace.

    For Chinese this keeps phrases like ``约定`` intact instead of degrading to
    single characters. Whitespace is skipped so a phrase split by a space still
    produces useful tokens.
    """
    chars = [ch for ch in (text or "") if not ch.isspace() and ch != "\x00"]
    return [chars[i] + chars[i + 1] for i in range(len(chars) - 1)]


def _fts_phrase(text: str) -> str:
    """Quote arbitrary user text as one FTS5 phrase (fails safe on ``*`` etc.)."""
    cleaned = (text or "").replace("\x00", " ").strip()
    return '"' + cleaned.replace('"', '""') + '"'


def _like_escape(text: str) -> str:
    # '!' is the ESCAPE character in the LIKE queries below; escape it first.
    return text.replace("!", "!!").replace("%", "!%").replace("_", "!_")


def _find_ci(haystack: str, needle: str) -> int:
    if not needle:
        return -1
    index = haystack.lower().find(needle.lower())
    if index >= 0:
        return index
    return haystack.find(needle)


def _truncate(text: str, limit: int) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "…"


def _try_create_trigram(conn: sqlite3.Connection) -> bool:
    """Create the preferred trigram FTS table; return False if unsupported."""
    try:
        conn.execute(_SCHEMA_FTS_TRIGRAM)
        return True
    except sqlite3.Error:
        return False


def _try_create_bigram(conn: sqlite3.Connection) -> bool:
    """Create the unicode61 + bigram fallback; return False if FTS is absent."""
    try:
        conn.execute(_SCHEMA_FTS_BIGRAM)
        return True
    except sqlite3.Error:
        return False


def _bm25_score(value: Any) -> float:
    """Convert FTS5 bm25 (lower is better) into a positive relevance score."""
    try:
        rank = float(value)
    except (TypeError, ValueError):
        return 0.5
    return 1.0 / (1.0 + abs(rank))


class EpisodicStore:
    """SQLite-backed message log with local, zero-LLM search."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None
        # Record the mode actually in use: "trigram", "unicode61_bigram", or
        # "like" when FTS5 itself is unavailable.
        self.fts_mode = "like"
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA busy_timeout=5000")
            self._conn = conn
            self._create_schema()
        except BaseException:
            conn.close()
            self._conn = None
            raise

    # ------------------------------------------------------------------
    # Schema / indexes
    # ------------------------------------------------------------------
    def _create_schema(self) -> None:
        conn = self._require_conn()
        with conn:
            conn.execute(_SCHEMA_MESSAGES)
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id)"
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_messages_ts ON messages(ts)")

        existing = self._detect_existing_fts()
        if existing is not None:
            self.fts_mode = existing
        elif _try_create_trigram(conn):
            self.fts_mode = "trigram"
        elif _try_create_bigram(conn):
            self.fts_mode = "unicode61_bigram"
        else:
            self.fts_mode = "like"

        # A database created by an older run (or copied without its FTS rows)
        # must not silently return stale/missing hits.
        self._sync_fts()

    def _detect_existing_fts(self) -> str | None:
        conn = self._require_conn()
        row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'messages_fts'"
        ).fetchone()
        if row is None:
            return None
        sql = (row["sql"] or "").lower()
        if "trigram" in sql:
            return "trigram"
        try:
            columns = {r["name"] for r in conn.execute("PRAGMA table_info(messages_fts)")}
        except sqlite3.Error:
            columns = set()
        if "tokens" in columns:
            return "unicode61_bigram"
        # Some other FTS schema: do not use it, but keep LIKE search working.
        return "like"

    def _sync_fts(self) -> None:
        if self.fts_mode == "like":
            return
        conn = self._require_conn()
        messages = int(conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0])
        indexed = int(conn.execute("SELECT COUNT(*) FROM messages_fts").fetchone()[0])
        if messages == indexed:
            return
        with conn:
            conn.execute("DELETE FROM messages_fts")
            rows = conn.execute("SELECT id, content FROM messages ORDER BY id").fetchall()
            for row in rows:
                self._index_row(int(row["id"]), row["content"])

    def _index_row(self, message_id: int, content: str) -> None:
        conn = self._require_conn()
        if self.fts_mode == "trigram":
            conn.execute(
                "INSERT INTO messages_fts(rowid, content) VALUES (?, ?)",
                (message_id, content),
            )
        elif self.fts_mode == "unicode61_bigram":
            tokens = " ".join(_bigrams(content))
            conn.execute(
                "INSERT INTO messages_fts(rowid, content, tokens) VALUES (?, ?, ?)",
                (message_id, content, tokens),
            )

    # ------------------------------------------------------------------
    # Connection lifecycle
    # ------------------------------------------------------------------
    def _require_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            raise MemoryError_("episodic store is closed")
        return self._conn

    def close(self) -> None:
        """Close the database connection; safe to call more than once."""
        with self._lock:
            if self._conn is None:
                return
            conn, self._conn = self._conn, None
            try:
                conn.commit()
            except sqlite3.Error:
                pass
            try:
                conn.close()
            except sqlite3.Error:
                pass

    def __enter__(self) -> "EpisodicStore":
        return self

    def __exit__(self, *exc_info: object) -> bool:
        self.close()
        return False

    # ------------------------------------------------------------------
    # Writes
    # ------------------------------------------------------------------
    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        *,
        turn: int = 0,
        ts: str | None = None,
        meta: dict | None = None,
    ) -> int:
        """Insert one message and index it for retrieval; return its row id."""
        text = "" if content is None else str(content)
        meta_json = json.dumps(meta or {}, ensure_ascii=False, sort_keys=True, default=str)
        ts_value = str(ts) if ts is not None else _utcnow_iso()
        with self._lock:
            conn = self._require_conn()
            with conn:
                cursor = conn.execute(
                    "INSERT INTO messages(session_id, role, content, turn, ts, meta) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (str(session_id), str(role), text, int(turn), ts_value, meta_json),
                )
                message_id = int(cursor.lastrowid)
                self._index_row(message_id, text)
            return message_id

    # ------------------------------------------------------------------
    # Read helpers
    # ------------------------------------------------------------------
    def _fts_match_expression(self, query: str) -> str | None:
        if self.fts_mode == "trigram":
            # A trigram needs three non-space characters; shorter queries go
            # straight to the LIKE fallback (this is the 2-Chinese-char case).
            if sum(1 for ch in query if not ch.isspace()) < 3:
                return None
            return _fts_phrase(query)
        if self.fts_mode == "unicode61_bigram":
            tokens = _bigrams(query)
            if not tokens:
                return None
            return " AND ".join(_fts_phrase(token) for token in tokens)
        return None

    def _fts_rows(
        self, query: str, session_id: str | None, limit: int
    ) -> list[sqlite3.Row]:
        expression = self._fts_match_expression(query)
        if expression is None:
            return []
        conn = self._require_conn()
        sql = (
            "SELECT m.id, m.session_id, m.role, m.content, m.turn, m.ts, m.meta, "
            "bm25(messages_fts) AS bm "
            "FROM messages_fts JOIN messages m ON m.id = messages_fts.rowid "
            "WHERE messages_fts MATCH ?"
        )
        params: list[Any] = [expression]
        if session_id is not None:
            sql += " AND m.session_id = ?"
            params.append(str(session_id))
        sql += " ORDER BY bm LIMIT ?"
        params.append(max(limit * 4, 20))
        try:
            return conn.execute(sql, params).fetchall()
        except (sqlite3.Error, ValueError):
            # Malformed queries must degrade, never crash the loop.
            return []

    def _like_rows(
        self, query: str, session_id: str | None, limit: int
    ) -> list[sqlite3.Row]:
        conn = self._require_conn()
        pattern = "%" + _like_escape(query.replace("\x00", "")) + "%"
        sql = (
            "SELECT m.id, m.session_id, m.role, m.content, m.turn, m.ts, m.meta "
            "FROM messages m WHERE m.content LIKE ? ESCAPE '!'"
        )
        params: list[Any] = [pattern]
        if session_id is not None:
            sql += " AND m.session_id = ?"
            params.append(str(session_id))
        sql += " ORDER BY m.id DESC LIMIT ?"
        params.append(max(limit * 4, 20))
        try:
            return conn.execute(sql, params).fetchall()
        except (sqlite3.Error, ValueError):
            return []

    def _session_context(
        self,
        session_id: str,
        window: int,
        cache: dict[str, tuple[list[sqlite3.Row], list[sqlite3.Row]]],
    ) -> tuple[list[sqlite3.Row], list[sqlite3.Row]]:
        if session_id in cache:
            return cache[session_id]
        conn = self._require_conn()
        head = conn.execute(
            "SELECT role, content FROM messages WHERE session_id = ? "
            "ORDER BY id ASC LIMIT ?",
            (session_id, window),
        ).fetchall()
        tail = conn.execute(
            "SELECT role, content FROM ("
            "  SELECT id, role, content FROM messages WHERE session_id = ? "
            "  ORDER BY id DESC LIMIT ?"
            ") ORDER BY id ASC",
            (session_id, window),
        ).fetchall()
        cache[session_id] = (head, tail)
        return head, tail

    @staticmethod
    def _format_messages(rows: list[sqlite3.Row]) -> str:
        lines: list[str] = []
        for row in rows:
            content = _truncate(row["content"], _MAX_CONTEXT_MESSAGE_CHARS)
            lines.append(f"{row['role']}: {content}")
        return "\n".join(lines)

    @staticmethod
    def _make_snippet(content: str, query: str) -> str:
        """Highlight the match with 【】 and show ~120 chars on each side."""
        index = _find_ci(content, query)
        if index < 0:
            return "[命中] " + _truncate(content, _SNIPPET_RADIUS * 2)
        start = max(0, index - _SNIPPET_RADIUS)
        end = min(len(content), index + len(query) + _SNIPPET_RADIUS)
        prefix = "…" if start > 0 else ""
        suffix = "…" if end < len(content) else ""
        highlighted = "【" + content[index : index + len(query)] + "】"
        body = (
            prefix
            + content[start:index]
            + highlighted
            + content[index + len(query) : end]
            + suffix
        )
        return "[命中] " + body

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------
    def search(
        self,
        query: str,
        *,
        session_id: str | None = None,
        limit: int = 5,
        window: int = 2,
    ) -> list[SearchHit]:
        """Search stored messages without any model call.

        Results are FTS hits first (best bm25), then LIKE-only matches. The
        ``segments`` list carries ``[开头]`` (first ``window`` messages),
        ``[命中]`` (the highlighted snippet), and ``[结尾]`` (last ``window``
        messages) so the model gets local context, never a paraphrase.
        """
        try:
            max_hits = int(limit)
        except (TypeError, ValueError):
            return []
        if max_hits <= 0:
            return []
        needle = str(query or "").strip()
        if not needle:
            return []

        with self._lock:
            self._require_conn()
            candidates: dict[int, tuple[sqlite3.Row, float]] = {}
            for row in self._fts_rows(needle, session_id, max_hits):
                candidates[int(row["id"])] = (row, _bm25_score(row["bm"]))
            # LIKE is the fallback, not a second full scan: it exists for
            # sub-trigram queries and hostile punctuation. If FTS already filled
            # the page, scanning every row again would only cost latency.
            if len(candidates) < max_hits:
                for row in self._like_rows(needle, session_id, max_hits):
                    message_id = int(row["id"])
                    if message_id not in candidates:
                        candidates[message_id] = (row, 0.5)

            context_window = max(0, int(window))
            cache: dict[str, tuple[list[sqlite3.Row], list[sqlite3.Row]]] = {}
            hits: list[SearchHit] = []
            for message_id, (row, score) in list(candidates.items())[:max_hits]:
                content = row["content"]
                snippet = self._make_snippet(content, needle)
                segments: list[str] = []
                if context_window > 0:
                    head, tail = self._session_context(row["session_id"], context_window, cache)
                    if head:
                        segments.append("[开头] " + self._format_messages(head))
                segments.append(snippet)
                if context_window > 0 and tail:
                    segments.append("[结尾] " + self._format_messages(tail))
                hits.append(
                    SearchHit(
                        id=message_id,
                        session_id=row["session_id"],
                        role=row["role"],
                        ts=row["ts"],
                        score=score,
                        snippet=snippet,
                        segments=segments,
                    )
                )
            return hits

    def recent(self, session_id: str, limit: int = 20) -> list[dict]:
        """Return the latest ``limit`` messages for a session in ascending id order."""
        try:
            count = int(limit)
        except (TypeError, ValueError):
            return []
        if count <= 0:
            return []
        with self._lock:
            conn = self._require_conn()
            rows = conn.execute(
                "SELECT * FROM ("
                "  SELECT id, session_id, role, content, turn, ts, meta FROM messages "
                "  WHERE session_id = ? ORDER BY id DESC LIMIT ?"
                ") ORDER BY id ASC",
                (str(session_id), count),
            ).fetchall()
            return [self._row_to_dict(row) for row in rows]

    def sessions(self) -> list[dict]:
        """Return per-session counts and last timestamps, newest session first."""
        with self._lock:
            conn = self._require_conn()
            rows = conn.execute(
                "SELECT session_id, COUNT(*) AS messages, MAX(ts) AS last_ts "
                "FROM messages GROUP BY session_id "
                "ORDER BY last_ts DESC, MAX(id) DESC"
            ).fetchall()
            return [dict(row) for row in rows]

    def stats(self) -> dict:
        """Return message count, session count, and the on-disk database size."""
        with self._lock:
            conn = self._require_conn()
            messages = int(conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0])
            sessions = int(
                conn.execute("SELECT COUNT(DISTINCT session_id) FROM messages").fetchone()[0]
            )
            try:
                db_bytes = int(self.db_path.stat().st_size)
            except OSError:
                db_bytes = 0
            return {"messages": messages, "sessions": sessions, "db_bytes": db_bytes}

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict:
        data = dict(row)
        raw_meta = data.get("meta")
        try:
            data["meta"] = json.loads(raw_meta) if raw_meta else {}
        except (TypeError, ValueError, json.JSONDecodeError):
            data["meta"] = {}
        return data
