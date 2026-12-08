"""Persistent document metadata, indexed chunks, chat history and source text."""
import hashlib
import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from .config import DB_PATH, UPLOAD_DIR, prepare_dirs


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def connect():
    prepare_dirs()
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def initialize():
    with connect() as db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS documents (
          id TEXT PRIMARY KEY, filename TEXT NOT NULL, sha256 TEXT NOT NULL UNIQUE,
          created_at TEXT NOT NULL, page_count INTEGER NOT NULL, chunk_count INTEGER NOT NULL,
          ocr_pages INTEGER NOT NULL, embedding_model TEXT NOT NULL, stored_path TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS chunks (
          id INTEGER PRIMARY KEY AUTOINCREMENT, doc_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
          page INTEGER NOT NULL, content TEXT NOT NULL, embedding BLOB NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
        CREATE TABLE IF NOT EXISTS messages (
          id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, role TEXT NOT NULL,
          content TEXT NOT NULL, sources_json TEXT NOT NULL DEFAULT '[]'
        );
        """)


def document_by_hash(digest):
    with connect() as db:
        row = db.execute("SELECT * FROM documents WHERE sha256=?", (digest,)).fetchone()
        return dict(row) if row else None


def add_document(filename, data, pages, chunks, vectors, model_name):
    digest = hashlib.sha256(data).hexdigest()
    existing = document_by_hash(digest)
    if existing:
        return existing, False
    doc_id = uuid.uuid4().hex
    safe_ext = Path(filename).suffix.lower()
    path = UPLOAD_DIR / (doc_id + safe_ext)
    path.write_bytes(data)
    try:
        with connect() as db:
            db.execute("""INSERT INTO documents VALUES (?,?,?,?,?,?,?,?,?)""", (
                doc_id, filename, digest, now(), len(pages), len(chunks),
                sum(page.ocr_used for page in pages), model_name, str(path)
            ))
            db.executemany(
                "INSERT INTO chunks(doc_id,page,content,embedding) VALUES (?,?,?,?)",
                [(doc_id, chunk.page, chunk.text,
                  np.asarray(vector, dtype=np.float32).tobytes()) for chunk, vector in zip(chunks, vectors)]
            )
        return {"id": doc_id, "filename": filename}, True
    except Exception:
        path.unlink(missing_ok=True)
        raise


def list_documents():
    with connect() as db:
        return [dict(row) for row in db.execute("SELECT * FROM documents ORDER BY created_at DESC")]


def delete_document(doc_id):
    with connect() as db:
        row = db.execute("SELECT stored_path FROM documents WHERE id=?", (doc_id,)).fetchone()
        if row:
            db.execute("DELETE FROM documents WHERE id=?", (doc_id,))
    if row:
        Path(row["stored_path"]).unlink(missing_ok=True)


def fetch_chunks(doc_ids):
    if not doc_ids:
        return []
    placeholders = ",".join("?" for _ in doc_ids)
    with connect() as db:
        rows = db.execute(f"""SELECT chunks.*,documents.filename,documents.embedding_model FROM chunks
            JOIN documents ON documents.id=chunks.doc_id
            WHERE doc_id IN ({placeholders}) ORDER BY chunks.id""", doc_ids).fetchall()
    return [{**dict(row), "embedding": np.frombuffer(row["embedding"], dtype=np.float32).copy()} for row in rows]


def save_message(role, content, sources=None):
    with connect() as db:
        db.execute("INSERT INTO messages(created_at,role,content,sources_json) VALUES (?,?,?,?)",
                   (now(), role, content, json.dumps(sources or [], ensure_ascii=False)))


def chat_history():
    with connect() as db:
        rows = db.execute("SELECT * FROM messages ORDER BY id").fetchall()
    return [{**dict(row), "sources": json.loads(row["sources_json"])} for row in rows]


def clear_history():
    with connect() as db:
        db.execute("DELETE FROM messages")
