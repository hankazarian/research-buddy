"""Database schema and operations for Research Buddy."""

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Generator

import sqlite_vec


SCHEMA_VERSION = 1

SCHEMA_SQL = """
-- Schema version tracking
CREATE TABLE IF NOT EXISTS schema_version (
    version INTEGER PRIMARY KEY
);

-- Sources (scraped pages)
CREATE TABLE IF NOT EXISTS sources (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    url TEXT UNIQUE NOT NULL,
    final_url TEXT,
    title TEXT,
    retrieved_at TEXT NOT NULL,
    content_hash TEXT,
    file_path TEXT,
    http_status INTEGER,
    mime_type TEXT,
    language TEXT,
    fetch_ms INTEGER,
    extractor_used TEXT
);

-- Chunks (text segments)
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    content TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    start_char INTEGER NOT NULL,
    end_char INTEGER NOT NULL,
    content_hash TEXT NOT NULL,
    created_at TEXT NOT NULL,
    token_count_est INTEGER
);

CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks(source_id);
CREATE INDEX IF NOT EXISTS idx_chunks_hash ON chunks(content_hash);

-- FTS5 for keyword search (external content mode)
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    content,
    content='chunks',
    content_rowid='id'
);

-- Triggers to keep FTS in sync
CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, content) VALUES (new.id, new.content);
END;

CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, content) VALUES('delete', old.id, old.content);
END;

CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, content) VALUES('delete', old.id, old.content);
    INSERT INTO chunks_fts(rowid, content) VALUES (new.id, new.content);
END;
"""

# Vector table created separately after sqlite-vec loads
VECTOR_TABLE_SQL = """
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_vec USING vec0(
    embedding float[768]
);
"""

# Global cache schema
CACHE_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS search_cache (
    query_hash TEXT PRIMARY KEY,
    query TEXT NOT NULL,
    response_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_cache_expires ON search_cache(expires_at);
"""


def load_sqlite_vec(conn: sqlite3.Connection) -> None:
    """Load sqlite-vec extension into connection."""
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)


def init_session_db(db_path: Path) -> None:
    """Initialize a session database with full schema."""
    db_path.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(db_path) as conn:
        # Enable foreign keys
        conn.execute("PRAGMA foreign_keys = ON")

        # Check if already initialized
        cursor = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='schema_version'"
        )
        if cursor.fetchone():
            return  # Already initialized

        # Create base schema
        conn.executescript(SCHEMA_SQL)

        # Load sqlite-vec and create vector table
        load_sqlite_vec(conn)
        conn.execute(VECTOR_TABLE_SQL)

        # Record schema version
        conn.execute("INSERT INTO schema_version (version) VALUES (?)", (SCHEMA_VERSION,))
        conn.commit()


def init_cache_db(db_path: Path) -> None:
    """Initialize the global search cache database."""
    db_path.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(db_path) as conn:
        conn.executescript(CACHE_SCHEMA_SQL)
        conn.commit()


@contextmanager
def get_session_db(db_path: Path) -> Generator[sqlite3.Connection, None, None]:
    """Get a connection to a session database with sqlite-vec loaded."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    load_sqlite_vec(conn)
    try:
        yield conn
    finally:
        conn.close()


@contextmanager
def get_cache_db(db_path: Path) -> Generator[sqlite3.Connection, None, None]:
    """Get a connection to the cache database."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def check_fts5_support() -> bool:
    """Check if SQLite supports FTS5."""
    with sqlite3.connect(":memory:") as conn:
        try:
            conn.execute("CREATE VIRTUAL TABLE test USING fts5(content)")
            return True
        except sqlite3.OperationalError:
            return False


def check_sqlite_vec_support() -> bool:
    """Check if sqlite-vec can be loaded."""
    with sqlite3.connect(":memory:") as conn:
        try:
            load_sqlite_vec(conn)
            return True
        except Exception:
            return False
