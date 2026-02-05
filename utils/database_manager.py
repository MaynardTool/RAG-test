from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class Notebook:
    id: int
    name: str
    created_at: str
    last_modified: str


@dataclass
class DocumentRecord:
    id: int
    notebook_id: int
    source_type: str
    source_path: str
    title: str
    chunk_count: int
    processed: int
    created_at: str


class DatabaseManager:
    """SQLite helper for notebooks, documents, and agent run logs."""
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS notebooks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT UNIQUE NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    last_modified TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    notebook_id INTEGER,
                    source_type TEXT,
                    source_path TEXT,
                    title TEXT,
                    chunk_count INTEGER,
                    processed BOOLEAN DEFAULT 0,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (notebook_id) REFERENCES notebooks(id) ON DELETE CASCADE
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS agent_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    notebook_id INTEGER,
                    query TEXT,
                    answer TEXT,
                    sources TEXT,
                    prompt TEXT,
                    analysis TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (notebook_id) REFERENCES notebooks(id) ON DELETE CASCADE
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS run_feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id INTEGER,
                    rating INTEGER,
                    comment TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (run_id) REFERENCES agent_runs(id) ON DELETE CASCADE
                );
                """
            )

    def create_notebook(self, name: str) -> Notebook:
        with self._connect() as conn:
            cursor = conn.execute(
                "INSERT INTO notebooks (name) VALUES (?)",
                (name,),
            )
            notebook_id = cursor.lastrowid
            row = conn.execute("SELECT * FROM notebooks WHERE id = ?", (notebook_id,)).fetchone()
            return Notebook(**dict(row))

    def list_notebooks(self) -> List[Notebook]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM notebooks ORDER BY created_at DESC").fetchall()
            return [Notebook(**dict(row)) for row in rows]

    def delete_notebook(self, notebook_id: int) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM notebooks WHERE id = ?", (notebook_id,))

    def add_document(
        self,
        notebook_id: int,
        source_type: str,
        source_path: str,
        title: str,
    ) -> DocumentRecord:
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO documents (notebook_id, source_type, source_path, title, chunk_count, processed)
                VALUES (?, ?, ?, ?, 0, 0)
                """,
                (notebook_id, source_type, source_path, title),
            )
            doc_id = cursor.lastrowid
            row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
            return DocumentRecord(**dict(row))

    def list_documents(self, notebook_id: int) -> List[DocumentRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM documents WHERE notebook_id = ? ORDER BY created_at DESC",
                (notebook_id,),
            ).fetchall()
            return [DocumentRecord(**dict(row)) for row in rows]

    def update_document_processed(self, doc_id: int, chunk_count: int) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE documents SET processed = 1, chunk_count = ? WHERE id = ?",
                (chunk_count, doc_id),
            )

    def update_document_metadata(self, doc_id: int, title: str, chunk_count: int) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE documents SET processed = 1, chunk_count = ?, title = ? WHERE id = ?",
                (chunk_count, title, doc_id),
            )

    def delete_document(self, doc_id: int) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))

    def reset_documents(self, notebook_id: int) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE documents SET processed = 0, chunk_count = 0 WHERE notebook_id = ?",
                (notebook_id,),
            )

    def log_run(
        self,
        notebook_id: int,
        query: str,
        answer: str,
        sources: List[Dict[str, Any]],
        prompt: str,
        analysis: str,
    ) -> int:
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO agent_runs (notebook_id, query, answer, sources, prompt, analysis)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (notebook_id, query, answer, json.dumps(sources), prompt, analysis),
            )
            return cursor.lastrowid

    def list_runs(self, notebook_id: int, limit: int = 50) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM agent_runs WHERE notebook_id = ?
                ORDER BY created_at DESC LIMIT ?
                """,
                (notebook_id, limit),
            ).fetchall()
            return [dict(row) for row in rows]

    def get_run(self, run_id: int) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM agent_runs WHERE id = ?", (run_id,)).fetchone()
            return dict(row) if row else None

    def add_feedback(self, run_id: int, rating: int, comment: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO run_feedback (run_id, rating, comment) VALUES (?, ?, ?)",
                (run_id, rating, comment),
            )

    def get_feedback(self, run_id: int) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM run_feedback WHERE run_id = ?", (run_id,)).fetchone()
            return dict(row) if row else None
