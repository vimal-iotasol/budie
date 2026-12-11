"""Persistent SQLite storage for full interview & call conversation history."""

from __future__ import annotations

import logging
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class StoredTurn:
    """A single persisted Q&A turn from a live call or screen analysis."""

    id: int
    session_id: int
    source_type: str
    question: str
    doc_context: str
    answer: str
    provider: str
    model: str
    created_at: str


class ConversationStore:
    """Thread-safe SQLite store persisting all Q&A sessions and turns for ongoing & future use."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path).expanduser().resolve()
        self._lock = threading.Lock()
        self._conn: Optional[sqlite3.Connection] = None
        self.active_session_id: Optional[int] = None
        self._init_db()

    def _get_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(self.db_path, timeout=5.0, check_same_thread=False)
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = NORMAL")
            conn.row_factory = sqlite3.Row
            self._conn = conn
        return self._conn

    def _init_db(self) -> None:
        with self._lock:
            conn = self._get_conn()
            conn.execute(
                "CREATE TABLE IF NOT EXISTS sessions ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "title TEXT NOT NULL DEFAULT '', "
                "started_at TEXT NOT NULL, "
                "updated_at TEXT NOT NULL)"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS turns ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "session_id INTEGER NOT NULL, "
                "source_type TEXT NOT NULL DEFAULT 'call', "
                "question TEXT NOT NULL, "
                "doc_context TEXT NOT NULL DEFAULT '', "
                "answer TEXT NOT NULL DEFAULT '', "
                "provider TEXT NOT NULL DEFAULT '', "
                "model TEXT NOT NULL DEFAULT '', "
                "created_at TEXT NOT NULL, "
                "FOREIGN KEY(session_id) REFERENCES sessions(id) ON DELETE CASCADE)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_turns_session_id ON turns(session_id, id)"
            )
            conn.commit()

    def close(self) -> None:
        """Close the SQLite connection cleanly."""
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None

    def start_session(self, title: str = "") -> int:
        """Create and activate a new conversation session in the database."""
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        clean_title = (title or f"Session {now}").strip()
        with self._lock:
            conn = self._get_conn()
            cur = conn.execute(
                "INSERT INTO sessions(title, started_at, updated_at) VALUES (?, ?, ?)",
                (clean_title, now, now),
            )
            conn.commit()
            self.active_session_id = int(cur.lastrowid)
            return self.active_session_id

    def get_or_create_active_session(self) -> int:
        """Return active session ID, creating one if none is set yet."""
        if self.active_session_id is not None:
            return self.active_session_id
        return self.start_session()

    def create_session(self, title: str = "") -> int:
        """Create a new session row without making it the active session.

        Used by features (e.g. the AI mock interview) that persist their own
        titled session while leaving the live call/test session untouched.
        """
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        clean_title = (title or f"Session {now}").strip()
        with self._lock:
            conn = self._get_conn()
            cur = conn.execute(
                "INSERT INTO sessions(title, started_at, updated_at) VALUES (?, ?, ?)",
                (clean_title, now, now),
            )
            conn.commit()
            return int(cur.lastrowid)

    def save_turn(
        self,
        question: str,
        answer: str,
        doc_context: str = "",
        source_type: str = "call",
        provider: str = "",
        model: str = "",
        session_id: Optional[int] = None,
    ) -> int:
        """Persist a completed Q&A turn to SQLite and return the new turn ID."""
        q_clean = (question or "").strip()
        a_clean = (answer or "").strip()
        if not q_clean and not a_clean:
            return 0

        sid = session_id if session_id is not None else self.get_or_create_active_session()
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        with self._lock:
            conn = self._get_conn()
            # Ensure referenced session row exists
            sess = conn.execute("SELECT title FROM sessions WHERE id = ?", (sid,)).fetchone()
            if sess is None:
                conn.execute(
                    "INSERT INTO sessions(id, title, started_at, updated_at) VALUES (?, ?, ?, ?)",
                    (sid, q_clean[:70] or f"Session {now}", now, now),
                )
            else:
                cur_title = sess["title"] or ""
                if (not cur_title or cur_title.startswith("Session ")) and q_clean:
                    new_title = q_clean[:72] + ("..." if len(q_clean) > 72 else "")
                    conn.execute(
                        "UPDATE sessions SET title = ?, updated_at = ? WHERE id = ?",
                        (new_title, now, sid),
                    )
                else:
                    conn.execute(
                        "UPDATE sessions SET updated_at = ? WHERE id = ?",
                        (now, sid),
                    )

            cur = conn.execute(
                "INSERT INTO turns(session_id, source_type, question, doc_context, answer, provider, model, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    sid,
                    source_type or "call",
                    q_clean,
                    (doc_context or "").strip(),
                    a_clean,
                    (provider or "").strip(),
                    (model or "").strip(),
                    now,
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    @staticmethod
    def _row_to_turn(row: sqlite3.Row) -> StoredTurn:
        return StoredTurn(
            id=int(row["id"]),
            session_id=int(row["session_id"]),
            source_type=str(row["source_type"]),
            question=str(row["question"]),
            doc_context=str(row["doc_context"]),
            answer=str(row["answer"]),
            provider=str(row["provider"]),
            model=str(row["model"]),
            created_at=str(row["created_at"]),
        )

    def get_session_turns(self, session_id: Optional[int] = None, limit: int = 200) -> list[StoredTurn]:
        """Return all turns for a session in chronological order."""
        sid = session_id if session_id is not None else self.active_session_id
        if sid is None:
            return []
        with self._lock:
            conn = self._get_conn()
            rows = conn.execute(
                "SELECT * FROM turns WHERE session_id = ? ORDER BY id ASC LIMIT ?",
                (sid, max(1, int(limit))),
            ).fetchall()
            return [self._row_to_turn(r) for r in rows]

    def get_recent_turns(self, limit: int = 100) -> list[StoredTurn]:
        """Return the most recent Q&A turns across all sessions."""
        with self._lock:
            conn = self._get_conn()
            rows = conn.execute(
                "SELECT * FROM turns ORDER BY id DESC LIMIT ?",
                (max(1, int(limit)),),
            ).fetchall()
            return [self._row_to_turn(r) for r in reversed(rows)]

    def search_turns(self, query: str, limit: int = 50) -> list[StoredTurn]:
        """Search saved questions, answers, and ServiceNowDocs excerpts by keyword."""
        q = (query or "").strip()
        if not q:
            return self.get_recent_turns(limit=limit)
        pattern = f"%{q}%"
        with self._lock:
            conn = self._get_conn()
            rows = conn.execute(
                "SELECT * FROM turns WHERE question LIKE ? OR answer LIKE ? OR doc_context LIKE ? "
                "ORDER BY id DESC LIMIT ?",
                (pattern, pattern, pattern, max(1, int(limit))),
            ).fetchall()
            return [self._row_to_turn(r) for r in rows]

    def list_sessions(self, limit: int = 40) -> list[dict]:
        """Return sessions ordered newest-first with turn counts."""
        with self._lock:
            conn = self._get_conn()
            rows = conn.execute(
                "SELECT s.id, s.title, s.started_at, s.updated_at, COUNT(t.id) AS turn_count "
                "FROM sessions s LEFT JOIN turns t ON s.id = t.session_id "
                "GROUP BY s.id HAVING turn_count > 0 "
                "ORDER BY s.id DESC LIMIT ?",
                (max(1, int(limit)),),
            ).fetchall()
            return [
                {
                    "id": int(r["id"]),
                    "title": str(r["title"]),
                    "started_at": str(r["started_at"]),
                    "updated_at": str(r["updated_at"]),
                    "turn_count": int(r["turn_count"]),
                }
                for r in rows
            ]

    def delete_session(self, session_id: int) -> None:
        """Delete a stored session and all its turns."""
        with self._lock:
            conn = self._get_conn()
            conn.execute("DELETE FROM turns WHERE session_id = ?", (int(session_id),))
            conn.execute("DELETE FROM sessions WHERE id = ?", (int(session_id),))
            conn.commit()

    def export_session_markdown(self, session_id: Optional[int] = None) -> str:
        """Build a clean post-interview Markdown study sheet from a stored session."""
        sid = session_id if session_id is not None else self.active_session_id
        if sid is None:
            return ""
        with self._lock:
            conn = self._get_conn()
            sess = conn.execute(
                "SELECT title, started_at, updated_at FROM sessions WHERE id = ?",
                (int(sid),),
            ).fetchone()
        turns = self.get_session_turns(session_id=sid, limit=500)
        if not turns:
            return ""

        title = str(sess["title"]) if sess else f"Interview Session #{sid}"
        started = str(sess["started_at"]) if sess else turns[0].created_at
        lines = [
            f"# Post-Interview Study Sheet: {title}",
            f"- **Date:** {started}",
            f"- **Questions Reviewed:** {len(turns)}",
            "",
            "## Key Questions Practiced",
        ]
        for idx, t in enumerate(turns, start=1):
            lines.append(f"- [ ] #{idx}. {t.question}")

        lines.extend(["", "## Detailed Q&A Notes", ""])
        for idx, t in enumerate(turns, start=1):
            badge = "Manual" if t.source_type == "manual" else ("Call" if t.source_type == "call" else ("Mock Interview" if t.source_type == "mock" else "Screen/Test"))
            lines.append(f"### #{idx} [{badge} · {t.created_at}] {t.question}")
            lines.append("")
            lines.append(t.answer)
            lines.append("")
        return "\n".join(lines).strip() + "\n"
