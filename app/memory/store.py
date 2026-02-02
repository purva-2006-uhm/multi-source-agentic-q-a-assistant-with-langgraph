import sqlite3
import json
from datetime import datetime
from pathlib import Path
import os

# Ensure we use an absolute path for the DB to avoid CWD issues
BASE_DIR = Path(os.getcwd())
DB_PATH = BASE_DIR / "memory.db"

class MemoryStore:
    def __init__(self):
        self.conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_db()

    def _init_db(self):
        cur = self.conn.cursor()
        schema_path = BASE_DIR / "app" / "memory" / "schema.sql"
        if not schema_path.exists():
            raise FileNotFoundError(f"Schema file not found at {schema_path}")
            
        cur.executescript(schema_path.read_text())
        self.conn.commit()

    # ---------- Session ----------
    def create_session(self, session_id: str):
        cur = self.conn.cursor()
        cur.execute(
            "INSERT OR IGNORE INTO sessions VALUES (?, ?)",
            (session_id, datetime.utcnow().isoformat())
        )
        self.conn.commit()

    # ---------- Messages ----------
    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        route: str | None = None,
        sources: list | None = None
    ):
        cur = self.conn.cursor()
        cur.execute(
            """
            INSERT INTO messages (session_id, role, content, route, sources, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                session_id,
                role,
                content,
                route,
                json.dumps(sources or []),
                datetime.utcnow().isoformat()
            )
        )
        self.conn.commit()

    def get_conversation(self, session_id: str) -> list[dict]:
        """Get history in format expected by LLM (Context Resolver)"""
        cur = self.conn.cursor()
        rows = cur.execute(
            "SELECT role, content FROM messages WHERE session_id=? ORDER BY id",
            (session_id,)
        ).fetchall()
        return [dict(r) for r in rows]

    def get_full_chat(self, session_id: str) -> list[dict]:
        """Get full history for UI display"""
        cur = self.conn.cursor()
        rows = cur.execute(
            """
            SELECT role, content, route, sources, created_at
            FROM messages
            WHERE session_id=?
            ORDER BY id
            """,
            (session_id,)
        ).fetchall()

        return [
            {
                **dict(r),
                "sources": json.loads(r["sources"] or "[]")
            }
            for r in rows
        ]
