import sqlite3
import json
from datetime import datetime
import os

DB_PATH = os.path.join("data", "chat_history.db")


def init_db():
    os.makedirs("data", exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    c = con.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            title      TEXT,
            created_at TEXT
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER,
            role       TEXT,
            content    TEXT,
            citations  TEXT DEFAULT NULL,
            ts         TEXT,
            FOREIGN KEY(session_id) REFERENCES sessions(id)
        )
    """)
    # Migration: add citations column if it doesn't exist yet
    existing_cols = [row[1] for row in c.execute("PRAGMA table_info(messages)").fetchall()]
    if "citations" not in existing_cols:
        c.execute("ALTER TABLE messages ADD COLUMN citations TEXT DEFAULT NULL")
    con.commit()
    con.close()


def create_session(title="New Chat") -> int:
    con = sqlite3.connect(DB_PATH)
    c = con.cursor()
    c.execute(
        "INSERT INTO sessions (title, created_at) VALUES (?, ?)",
        (title, datetime.now().isoformat()),
    )
    con.commit()
    sid = c.lastrowid
    con.close()
    return sid


def list_sessions() -> list:
    con = sqlite3.connect(DB_PATH)
    rows = con.cursor().execute(
        "SELECT id, title FROM sessions ORDER BY id DESC"
    ).fetchall()
    con.close()
    return rows


def save_message(session_id: int, role: str, content: str):
    con = sqlite3.connect(DB_PATH)
    c = con.cursor()
    c.execute(
        "INSERT INTO messages (session_id, role, content, ts) VALUES (?, ?, ?, ?)",
        (session_id, role, content, datetime.now().isoformat()),
    )
    con.commit()
    con.close()


def save_message_with_citations(
    session_id: int, role: str, content: str, citations: list
):
    """Save a message with serialised citation metadata."""
    con = sqlite3.connect(DB_PATH)
    c = con.cursor()
    c.execute(
        "INSERT INTO messages (session_id, role, content, citations, ts) VALUES (?, ?, ?, ?, ?)",
        (session_id, role, content, json.dumps(citations), datetime.now().isoformat()),
    )
    con.commit()
    con.close()


def get_messages(session_id: int) -> list:
    con = sqlite3.connect(DB_PATH)
    rows = con.cursor().execute(
        "SELECT role, content FROM messages WHERE session_id=? ORDER BY id ASC",
        (session_id,),
    ).fetchall()
    con.close()
    return rows


def get_messages_with_citations(session_id: int) -> list:
    """Returns list of (role, content, citations_list) tuples."""
    con = sqlite3.connect(DB_PATH)
    rows = con.cursor().execute(
        "SELECT role, content, citations FROM messages WHERE session_id=? ORDER BY id ASC",
        (session_id,),
    ).fetchall()
    con.close()
    result = []
    for role, content, cit_json in rows:
        try:
            citations = json.loads(cit_json) if cit_json else []
        except Exception:
            citations = []
        result.append((role, content, citations))
    return result


def rename_session(session_id: int, new_title: str):
    con = sqlite3.connect(DB_PATH)
    con.cursor().execute(
        "UPDATE sessions SET title=? WHERE id=?", (new_title, session_id)
    )
    con.commit()
    con.close()


def delete_session(session_id: int):
    con = sqlite3.connect(DB_PATH)
    c = con.cursor()
    c.execute("DELETE FROM messages WHERE session_id=?", (session_id,))
    c.execute("DELETE FROM sessions WHERE id=?", (session_id,))
    con.commit()
    con.close()
