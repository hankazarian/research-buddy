"""Vector and FTS indexing operations."""

import struct
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from research_buddy.chunker import Chunk
from research_buddy.config import config
from research_buddy.db import get_session_db
from research_buddy.scraper import ScrapedContent


def index_source(
    db_path: Path,
    source: ScrapedContent,
    chunks: list[Chunk],
    embeddings: list[list[float]],
    artifact_path: str,
) -> int:
    """
    Index a scraped source with its chunks and embeddings.

    Args:
        db_path: Path to session database
        source: Scraped content
        chunks: Text chunks
        embeddings: Embedding vectors for each chunk
        artifact_path: Relative path to markdown artifact

    Returns:
        source_id
    """
    now = datetime.now(timezone.utc).isoformat()

    with get_session_db(db_path) as conn:
        # Insert source
        cursor = conn.execute(
            """
            INSERT INTO sources (
                url, final_url, title, retrieved_at, content_hash,
                file_path, http_status, extractor_used, fetch_ms
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                source.url,
                source.final_url,
                source.title,
                now,
                source.content_hash,
                artifact_path,
                source.http_status,
                source.extractor_used,
                source.fetch_ms,
            ),
        )
        source_id = cursor.lastrowid

        # Insert chunks
        for chunk, embedding in zip(chunks, embeddings):
            cursor = conn.execute(
                """
                INSERT INTO chunks (
                    source_id, content, chunk_index, start_char, end_char,
                    content_hash, created_at, token_count_est
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    source_id,
                    chunk.content,
                    chunk.chunk_index,
                    chunk.start_char,
                    chunk.end_char,
                    source.content_hash,  # Use source hash for chunk
                    now,
                    chunk.token_count_est,
                ),
            )
            chunk_id = cursor.lastrowid

            # Insert embedding into vec table
            embedding_blob = _float_list_to_blob(embedding)
            conn.execute(
                "INSERT INTO chunks_vec (rowid, embedding) VALUES (?, ?)",
                (chunk_id, embedding_blob),
            )

        conn.commit()
        return source_id


def search_vector(
    db_path: Path,
    query_embedding: list[float],
    top_n: int | None = None,
) -> list[dict[str, Any]]:
    """
    Search for similar chunks by vector similarity.

    Args:
        db_path: Path to session database
        query_embedding: Query embedding vector
        top_n: Number of results (default from config)

    Returns:
        List of {chunk_id, content, source_url, title, similarity_score, ...}
    """
    top_n = top_n or config.vector_top_n
    query_blob = _float_list_to_blob(query_embedding)

    with get_session_db(db_path) as conn:
        # sqlite-vec uses distance, lower is better
        # We convert to similarity score (1 - distance for cosine)
        results = conn.execute(
            """
            SELECT
                c.id as chunk_id,
                c.content,
                c.chunk_index,
                c.start_char,
                c.end_char,
                s.url as source_url,
                s.title,
                s.file_path as artifact_path,
                vec_distance_cosine(v.embedding, ?) as distance
            FROM chunks_vec v
            JOIN chunks c ON v.rowid = c.id
            JOIN sources s ON c.source_id = s.id
            ORDER BY distance ASC
            LIMIT ?
            """,
            (query_blob, top_n),
        ).fetchall()

        return [
            {
                "chunk_id": r["chunk_id"],
                "content": r["content"],
                "chunk_index": r["chunk_index"],
                "start_char": r["start_char"],
                "end_char": r["end_char"],
                "source_url": r["source_url"],
                "title": r["title"],
                "artifact_path": r["artifact_path"],
                "similarity_score": 1 - r["distance"],  # Convert distance to similarity
            }
            for r in results
        ]


def search_fts(
    db_path: Path,
    query: str,
    top_n: int | None = None,
) -> list[dict[str, Any]]:
    """
    Search for chunks by keyword (FTS5 BM25).

    Args:
        db_path: Path to session database
        query: Search query
        top_n: Number of results (default from config)

    Returns:
        List of {chunk_id, content, source_url, title, bm25_score, ...}
    """
    top_n = top_n or config.fts_top_n
    
    # Sanitize query for FTS5
    safe_query = _sanitize_fts_query(query)
    if not safe_query:
        return []

    with get_session_db(db_path) as conn:
        try:
            results = conn.execute(
                """
                SELECT
                    c.id as chunk_id,
                    c.content,
                    c.chunk_index,
                    c.start_char,
                    c.end_char,
                    s.url as source_url,
                    s.title,
                    s.file_path as artifact_path,
                    bm25(chunks_fts) as bm25_score
                FROM chunks_fts
                JOIN chunks c ON chunks_fts.rowid = c.id
                JOIN sources s ON c.source_id = s.id
                WHERE chunks_fts MATCH ?
                ORDER BY bm25_score ASC
                LIMIT ?
                """,
                (safe_query, top_n),
            ).fetchall()
        except Exception:
            # FTS query failed, return empty results
            return []

        return [
            {
                "chunk_id": r["chunk_id"],
                "content": r["content"],
                "chunk_index": r["chunk_index"],
                "start_char": r["start_char"],
                "end_char": r["end_char"],
                "source_url": r["source_url"],
                "title": r["title"],
                "artifact_path": r["artifact_path"],
                "bm25_score": abs(r["bm25_score"]),  # BM25 returns negative, lower is better
            }
            for r in results
        ]


def _sanitize_fts_query(query: str) -> str:
    """Sanitize a query for FTS5 MATCH syntax."""
    import re
    # Remove special FTS5 characters that could cause syntax errors
    # Keep alphanumeric, spaces, and basic punctuation
    words = re.findall(r'\w+', query)
    if not words:
        return ""
    # Join with spaces for OR-style matching
    return " ".join(words)


def hybrid_search(
    db_path: Path,
    query: str,
    query_embedding: list[float],
    top_vector: int | None = None,
    top_fts: int | None = None,
    rrf_k: int | None = None,
) -> list[dict[str, Any]]:
    """
    Hybrid search combining vector and FTS with RRF fusion.

    Args:
        db_path: Session database path
        query: Text query for FTS
        query_embedding: Query embedding for vector search
        top_vector: Top N vector results
        top_fts: Top N FTS results
        rrf_k: RRF constant (default 60)

    Returns:
        Fused results ordered by RRF score
    """
    top_vector = top_vector or config.vector_top_n
    top_fts = top_fts or config.fts_top_n
    rrf_k = rrf_k or config.rrf_k

    # Get results from both methods
    vector_results = search_vector(db_path, query_embedding, top_vector)
    fts_results = search_fts(db_path, query, top_fts)

    # Build rank maps
    vector_ranks = {r["chunk_id"]: i + 1 for i, r in enumerate(vector_results)}
    fts_ranks = {r["chunk_id"]: i + 1 for i, r in enumerate(fts_results)}

    # Collect all chunk IDs
    all_chunks = {}
    for r in vector_results:
        all_chunks[r["chunk_id"]] = r
    for r in fts_results:
        if r["chunk_id"] not in all_chunks:
            all_chunks[r["chunk_id"]] = r

    # Calculate RRF scores
    scored = []
    for chunk_id, chunk_data in all_chunks.items():
        rrf_score = 0.0

        if chunk_id in vector_ranks:
            rrf_score += 1 / (rrf_k + vector_ranks[chunk_id])
        if chunk_id in fts_ranks:
            rrf_score += 1 / (rrf_k + fts_ranks[chunk_id])

        chunk_data["rrf_score"] = rrf_score
        scored.append(chunk_data)

    # Sort by RRF score descending
    scored.sort(key=lambda x: x["rrf_score"], reverse=True)

    return scored


def get_index_stats(db_path: Path) -> dict[str, Any]:
    """Get statistics about the indexed data."""
    with get_session_db(db_path) as conn:
        source_count = conn.execute("SELECT COUNT(*) FROM sources").fetchone()[0]
        chunk_count = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]

        return {
            "sources_scraped": source_count,
            "chunks_created": chunk_count,
            "embedding_model": config.embedding_model,
            "embedding_dim": config.embedding_dim,
        }


def _float_list_to_blob(floats: list[float]) -> bytes:
    """Convert list of floats to binary blob for sqlite-vec."""
    return struct.pack(f"{len(floats)}f", *floats)


def _blob_to_float_list(blob: bytes) -> list[float]:
    """Convert binary blob back to list of floats."""
    count = len(blob) // 4
    return list(struct.unpack(f"{count}f", blob))
