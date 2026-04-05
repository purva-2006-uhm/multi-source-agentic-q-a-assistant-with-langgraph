import json
import sqlite3
from datetime import datetime
import streamlit as st

from app.config import get_sessions_db_path

DB_PATH = get_sessions_db_path()
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

class SessionStore:
    def __init__(self):
        self.conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_db()

    def _init_db(self):
        self.conn.execute("""
        CREATE TABLE IF NOT EXISTS saved_sessions (
            session_id TEXT PRIMARY KEY,
            name TEXT,
            data TEXT,
            created_at TEXT
        )
        """)
        self.conn.commit()

    def save_session(self, session_id: str, name: str, data: dict):
        """Save the full session state (chat history + memory)"""
        has_messages = bool(data.get("messages") or data.get("chat_history"))
        has_memory = bool(data.get("memory"))

        if not has_messages and not has_memory:
            st.warning("Cannot save empty session.")
            return

        self.conn.execute(
            """
            INSERT OR REPLACE INTO saved_sessions (session_id, name, data, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (
                session_id,
                name,
                json.dumps(data),
                datetime.utcnow().isoformat()
            )
        )
        self.conn.commit()

    def list_sessions(self):
        """List all saved sessions ordered by creation time"""
        rows = self.conn.execute(
            "SELECT session_id, name, created_at FROM saved_sessions ORDER BY created_at DESC"
        ).fetchall()
        return [dict(r) for r in rows]

    def load_session(self, session_id: str) -> dict:
        """Load session data by ID"""
        row = self.conn.execute(
            "SELECT data FROM saved_sessions WHERE session_id=?",
            (session_id,)
        ).fetchone()

        return json.loads(row["data"]) if row else {}
    
    def delete_session(self, session_id: str):
        """Delete a saved session"""
        self.conn.execute("DELETE FROM saved_sessions WHERE session_id=?", (session_id,))
        self.conn.commit()
