"""Persistent conversation memory in SQLite (survives page refreshes and restarts).

Short-term memory is the last few exchanges of a conversation, passed to the
query rewriter so follow-up questions ("and for children?") can be understood.
Everything stays on the local machine.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    language TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    meta TEXT,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages(conversation_id, id);
"""


class ConversationStore:
    def __init__(self, path: Path | str):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.executescript(SCHEMA)

    def create(self, title: str = "New conversation", language: str | None = None) -> str:
        cid = uuid.uuid4().hex
        now = time.time()
        with self._lock, self._db:
            self._db.execute(
                "INSERT INTO conversations VALUES (?, ?, ?, ?, ?)", (cid, title[:80], language, now, now)
            )
        return cid

    def exists(self, cid: str) -> bool:
        return self._db.execute("SELECT 1 FROM conversations WHERE id = ?", (cid,)).fetchone() is not None

    def add_message(self, cid: str, role: str, content: str, meta: dict | None = None) -> None:
        now = time.time()
        with self._lock, self._db:
            self._db.execute(
                "INSERT INTO messages (conversation_id, role, content, meta, created_at) VALUES (?, ?, ?, ?, ?)",
                (cid, role, content, json.dumps(meta, ensure_ascii=False) if meta else None, now),
            )
            self._db.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, cid))
            if role == "user":  # the first question names the conversation
                self._db.execute(
                    "UPDATE conversations SET title = ? WHERE id = ? AND title = 'New conversation'",
                    (content[:80], cid),
                )

    def messages(self, cid: str) -> list[dict]:
        rows = self._db.execute(
            "SELECT role, content, meta, created_at FROM messages WHERE conversation_id = ? ORDER BY id", (cid,)
        ).fetchall()
        return [
            {"role": r["role"], "content": r["content"], "meta": json.loads(r["meta"]) if r["meta"] else None,
             "created_at": r["created_at"]}
            for r in rows
        ]

    def history_pairs(self, cid: str, turns: int) -> list[tuple[str, str]]:
        """The last `turns` (user, assistant) exchanges, oldest first."""
        msgs = self.messages(cid)
        pairs = []
        for i in range(len(msgs) - 1):
            if msgs[i]["role"] == "user" and msgs[i + 1]["role"] == "assistant":
                pairs.append((msgs[i]["content"], msgs[i + 1]["content"]))
        return pairs[-turns:] if turns > 0 else []

    def list(self, limit: int = 50) -> list[dict]:
        rows = self._db.execute(
            "SELECT c.id, c.title, c.language, c.created_at, c.updated_at, COUNT(m.id) AS n "
            "FROM conversations c LEFT JOIN messages m ON m.conversation_id = c.id "
            "GROUP BY c.id ORDER BY c.updated_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]

    def rename(self, cid: str, title: str) -> None:
        with self._lock, self._db:
            self._db.execute("UPDATE conversations SET title = ? WHERE id = ?", (title[:80], cid))

    def delete(self, cid: str) -> None:
        with self._lock, self._db:
            self._db.execute("DELETE FROM conversations WHERE id = ?", (cid,))

    def clear(self) -> None:
        with self._lock, self._db:
            self._db.execute("DELETE FROM conversations")
