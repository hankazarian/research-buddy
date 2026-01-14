"""Session management utilities."""

import shutil
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

from research_buddy.config import config
from research_buddy.db import get_session_db


def list_sessions() -> list[dict[str, Any]]:
    """List all research sessions with stats."""
    sessions = []

    if not config.sessions_dir.exists():
        return sessions

    for session_dir in config.sessions_dir.iterdir():
        if not session_dir.is_dir():
            continue

        db_path = session_dir / "session.db"
        if not db_path.exists():
            continue

        try:
            with get_session_db(db_path) as conn:
                source_count = conn.execute("SELECT COUNT(*) FROM sources").fetchone()[0]
                chunk_count = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]

                # Get last update time from most recent source
                last_updated = conn.execute(
                    "SELECT MAX(retrieved_at) FROM sources"
                ).fetchone()[0]

                sessions.append({
                    "topic_slug": session_dir.name,
                    "source_count": source_count,
                    "chunk_count": chunk_count,
                    "last_updated": last_updated or "unknown",
                    "path": str(session_dir),
                })
        except Exception:
            # Skip corrupted sessions
            continue

    return sorted(sessions, key=lambda x: x.get("last_updated", ""), reverse=True)


def get_session_details(topic_slug: str) -> dict[str, Any]:
    """Get detailed information about a session."""
    session_dir = config.session_dir(topic_slug)
    db_path = session_dir / "session.db"

    if not db_path.exists():
        raise ValueError(f"Session not found: {topic_slug}")

    with get_session_db(db_path) as conn:
        source_count = conn.execute("SELECT COUNT(*) FROM sources").fetchone()[0]
        chunk_count = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]

        sources = conn.execute(
            "SELECT url, title, retrieved_at FROM sources ORDER BY retrieved_at DESC"
        ).fetchall()

    # List artifacts
    artifacts_dir = session_dir / "artifacts"
    artifacts = []
    if artifacts_dir.exists():
        artifacts = [f.name for f in artifacts_dir.iterdir() if f.suffix == ".md"]

    return {
        "topic_slug": topic_slug,
        "source_count": source_count,
        "chunk_count": chunk_count,
        "sources": [
            {"url": s["url"], "title": s["title"], "retrieved_at": s["retrieved_at"]}
            for s in sources
        ],
        "artifacts": sorted(artifacts),
        "path": str(session_dir),
    }


def delete_session(topic_slug: str) -> None:
    """Delete a research session."""
    session_dir = config.session_dir(topic_slug)

    if not session_dir.exists():
        raise ValueError(f"Session not found: {topic_slug}")

    shutil.rmtree(session_dir)


def export_session(topic_slug: str, output_path: str | None = None) -> str:
    """Export a session as a zip archive."""
    session_dir = config.session_dir(topic_slug)

    if not session_dir.exists():
        raise ValueError(f"Session not found: {topic_slug}")

    if output_path:
        zip_path = Path(output_path)
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        zip_path = Path(f"{topic_slug}_{timestamp}.zip")

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for file in session_dir.rglob("*"):
            if file.is_file():
                arcname = file.relative_to(session_dir)
                zf.write(file, arcname)

    return str(zip_path)


def import_session(zip_path: str) -> str:
    """Import a session from a zip archive."""
    zip_file = Path(zip_path)

    if not zip_file.exists():
        raise ValueError(f"File not found: {zip_path}")

    # Extract to temp location first to determine topic slug
    with zipfile.ZipFile(zip_file, "r") as zf:
        # Determine topic slug from zip name or content
        topic_slug = zip_file.stem.split("_")[0]

        session_dir = config.session_dir(topic_slug)

        if session_dir.exists():
            raise ValueError(f"Session already exists: {topic_slug}")

        session_dir.mkdir(parents=True, exist_ok=True)
        zf.extractall(session_dir)

    return topic_slug


def find_session() -> str | None:
    """Find a session to use (returns slug if only one exists)."""
    sessions = list_sessions()

    if len(sessions) == 1:
        return sessions[0]["topic_slug"]

    return None


def get_session_db_path(topic_slug: str) -> Path:
    """Get the database path for a session."""
    db_path = config.session_dir(topic_slug) / "session.db"

    if not db_path.exists():
        raise ValueError(f"Session not found: {topic_slug}")

    return db_path
