"""Ask command - question answering with hybrid retrieval."""

import asyncio
import re
from typing import Any

from research_buddy.config import config
from research_buddy.indexer import hybrid_search
from research_buddy.llm import OllamaClient, estimate_tokens


def ask_question(
    question: str,
    session_slug: str | None = None,
    top_vector: int | None = None,
    top_fts: int | None = None,
) -> dict[str, Any]:
    """
    Answer a question using session knowledge with strict citations.

    Args:
        question: Question to answer
        session_slug: Session to query (auto-detect if only one)
        top_vector: Top N vector results
        top_fts: Top N FTS results

    Returns:
        Answer result dict matching JSON contract
    """
    return asyncio.run(
        _async_ask_question(
            question=question,
            session_slug=session_slug,
            top_vector=top_vector,
            top_fts=top_fts,
        )
    )


async def _async_ask_question(
    question: str,
    session_slug: str | None,
    top_vector: int | None,
    top_fts: int | None,
) -> dict[str, Any]:
    """Async implementation of ask."""
    from research_buddy.session import find_session, get_session_db_path

    top_vector = top_vector or config.vector_top_n
    top_fts = top_fts or config.fts_top_n

    # Find session
    if session_slug:
        db_path = get_session_db_path(session_slug)
    else:
        session_slug = find_session()
        if not session_slug:
            return {
                "session": None,
                "question": question,
                "answer": "",
                "citations": [],
                "warnings": [],
                "errors": [{"error": "No session found. Run 'research query' first."}],
            }
        db_path = get_session_db_path(session_slug)

    warnings = []
    errors = []

    # Embed question
    llm = OllamaClient()
    try:
        question_embedding = await llm.embed(question)
    except Exception as e:
        return {
            "session": session_slug,
            "question": question,
            "answer": "",
            "citations": [],
            "warnings": [],
            "errors": [{"error": f"Embedding failed: {e}"}],
        }

    # Hybrid retrieval
    try:
        results = hybrid_search(
            db_path=db_path,
            query=question,
            query_embedding=question_embedding,
            top_vector=top_vector,
            top_fts=top_fts,
            rrf_k=config.rrf_k,
        )
    except Exception as e:
        return {
            "session": session_slug,
            "question": question,
            "answer": "",
            "citations": [],
            "warnings": [],
            "errors": [{"error": f"Search failed: {e}"}],
        }

    if not results:
        return {
            "session": session_slug,
            "question": question,
            "answer": "No relevant information found in the session.",
            "citations": [],
            "retrieval": {
                "vector_top_n": top_vector,
                "fts_top_n": top_fts,
                "fusion": {"method": "rrf", "k": config.rrf_k},
            },
            "warnings": [],
            "errors": [],
        }

    # Token budgeting - use top chunks within budget
    max_context_tokens = 8000 * config.context_budget_ratio  # Estimate 8k context
    selected_chunks = []
    current_tokens = 0

    for chunk in results[: config.context_chunk_cap]:
        chunk_tokens = estimate_tokens(chunk["content"])
        if current_tokens + chunk_tokens > max_context_tokens:
            break
        selected_chunks.append(chunk)
        current_tokens += chunk_tokens

    # Build context with citation markers
    context_parts = []
    for chunk in selected_chunks:
        context_parts.append(f"[CIT:{chunk['chunk_id']}] {chunk['content']}")

    context = "\n\n".join(context_parts)

    # Generate answer
    system = """You are a research assistant answering questions based on provided context.

RULES:
1. Only use information from the provided context
2. Cite every non-trivial claim using (CIT:ID) format
3. If the context doesn't contain the answer, say so clearly
4. Be concise and direct"""

    prompt = f"""Question: {question}

Context:
{context}

Answer the question with citations."""

    try:
        answer = await llm.generate(prompt, system=system, temperature=0.3)
    except Exception as e:
        errors.append({"error": f"Generation failed: {e}"})
        answer = ""

    # Extract citations from answer
    cited_ids = set(int(m) for m in re.findall(r"\(CIT:(\d+)\)", answer))

    # Build citation metadata
    citations = []
    for chunk in selected_chunks:
        if chunk["chunk_id"] in cited_ids:
            citations.append({
                "chunk_id": chunk["chunk_id"],
                "source_url": chunk["source_url"],
                "title": chunk["title"],
                "artifact_path": chunk["artifact_path"],
                "start_char": chunk["start_char"],
                "end_char": chunk["end_char"],
                "similarity_score": chunk.get("similarity_score", chunk.get("rrf_score", 0)),
            })

    return {
        "session": session_slug,
        "question": question,
        "answer": answer,
        "citations": citations,
        "retrieval": {
            "vector_top_n": top_vector,
            "fts_top_n": top_fts,
            "fusion": {"method": "rrf", "k": config.rrf_k},
            "context_budget_ratio": config.context_budget_ratio,
            "context_chunk_cap": config.context_chunk_cap,
        },
        "warnings": warnings,
        "errors": errors,
    }
