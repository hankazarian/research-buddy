"""Main research workflow orchestration."""

import asyncio
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from research_buddy.chunker import chunk_text, merge_small_chunks
from research_buddy.config import config
from research_buddy.db import init_session_db
from research_buddy.indexer import get_index_stats, index_source
from research_buddy.llm import OllamaClient, analyze_search_results
from research_buddy.scraper import scrape_urls
from research_buddy.search import results_to_dict, search_brave


def slugify(text: str) -> str:
    """Convert text to URL-friendly slug."""
    text = text.lower().strip()
    text = re.sub(r"[^\w\s-]", "", text)
    text = re.sub(r"[\s_]+", "-", text)
    text = re.sub(r"-+", "-", text)
    return text[:50].strip("-")


def run_research_workflow(
    topic: str,
    max_results: int = 7,
    max_refinements: int = 3,
    interactive: bool = False,
    session_slug: str | None = None,
    force: bool = False,
    use_playwright: bool = True,
) -> dict[str, Any]:
    """
    Run the full research workflow.

    1. Search Brave for topic
    2. Analyze with Qwen (refine loop)
    3. Scrape selected URLs
    4. Chunk and embed
    5. Index in sqlite-vec + FTS5
    6. Generate summary

    Returns:
        Session result dict matching JSON contract
    """
    return asyncio.run(
        _async_research_workflow(
            topic=topic,
            max_results=max_results,
            max_refinements=max_refinements,
            interactive=interactive,
            session_slug=session_slug,
            force=force,
            use_playwright=use_playwright,
        )
    )


async def _async_research_workflow(
    topic: str,
    max_results: int,
    max_refinements: int,
    interactive: bool,
    session_slug: str | None,
    force: bool,
    use_playwright: bool,
) -> dict[str, Any]:
    """Async implementation of research workflow."""
    # Initialize session
    topic_slug = session_slug or slugify(topic)
    session_id = str(uuid.uuid4())
    session_dir = config.session_dir(topic_slug)
    artifacts_dir = session_dir / "artifacts"
    db_path = session_dir / "session.db"

    config.ensure_dirs()
    session_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    # Initialize database
    init_session_db(db_path)

    # Track queries and results
    queries = [{"query": topic, "type": "initial"}]
    sources_considered = []
    sources_selected = []
    warnings = []
    errors = []

    # Search loop with refinement
    current_query = topic
    refinement_count = 0

    while True:
        # Search
        try:
            results = await search_brave(current_query, max_results)
            results_dicts = results_to_dict(results)
            sources_considered.extend(results_dicts)
        except Exception as e:
            errors.append({"stage": "search", "error": str(e)})
            break

        # Analyze with Qwen
        try:
            analysis = await analyze_search_results(current_query, results_dicts)
        except Exception as e:
            # Fallback: accept top results
            analysis = {
                "action": "accept",
                "selected_urls": [
                    {"url": r["url"], "title": r["title"], "reason": "Fallback"}
                    for r in results_dicts[:5]
                ],
                "rationale": [f"Analysis failed: {e}"],
            }
            warnings.append({"stage": "analysis", "warning": str(e)})

        # Handle action
        if analysis["action"] == "refine" and refinement_count < max_refinements:
            refined_query = analysis.get("refined_query")
            if refined_query and refined_query != current_query:
                current_query = refined_query
                queries.append({"query": refined_query, "type": "refinement"})
                refinement_count += 1
                continue

        # Accept results
        sources_selected = analysis.get("selected_urls", [])
        break

    # Interactive review
    if interactive and sources_selected:
        # In a real implementation, this would prompt the user
        # For now, just proceed
        pass

    # Scrape selected URLs
    urls_to_scrape = [s["url"] for s in sources_selected]
    scraped = await scrape_urls(urls_to_scrape, use_playwright=use_playwright)

    # Process scraped content
    artifacts = []
    llm = OllamaClient()

    for i, source in enumerate(scraped):
        if source.error:
            warnings.append({
                "url": source.url,
                "error": source.error,
                "action": "skipped",
            })
            continue

        if not source.content.strip():
            warnings.append({
                "url": source.url,
                "error": "Empty content",
                "action": "skipped",
            })
            continue

        # Save artifact
        artifact_filename = f"{i + 1:03d}.md"
        artifact_path = artifacts_dir / artifact_filename
        _save_artifact(artifact_path, source)

        # Chunk
        chunks = chunk_text(source.content)
        chunks = merge_small_chunks(chunks)

        if not chunks:
            continue

        # Embed (serial to avoid OOM)
        embeddings = []
        for chunk in chunks:
            try:
                embedding = await llm.embed(chunk.content)
                embeddings.append(embedding)
            except Exception as e:
                warnings.append({
                    "url": source.url,
                    "error": f"Embedding failed: {e}",
                    "action": "partial",
                })
                break

        if len(embeddings) != len(chunks):
            continue

        # Index
        try:
            index_source(
                db_path=db_path,
                source=source,
                chunks=chunks,
                embeddings=embeddings,
                artifact_path=f"artifacts/{artifact_filename}",
            )
            artifacts.append({
                "artifact_id": f"a{i + 1}",
                "path": f"artifacts/{artifact_filename}",
                "source_url": source.url,
                "content_hash": source.content_hash,
            })
        except Exception as e:
            errors.append({
                "url": source.url,
                "error": f"Indexing failed: {e}",
            })

    # Get stats
    index_stats = get_index_stats(db_path)

    # Generate summary
    summary = ""
    summary_citations = []

    if artifacts:
        try:
            summary, summary_citations = await _generate_summary(
                topic=topic,
                db_path=db_path,
                llm=llm,
            )
        except Exception as e:
            warnings.append({"stage": "summary", "warning": str(e)})

    return {
        "session_id": session_id,
        "topic": topic,
        "topic_slug": topic_slug,
        "status": "complete",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "queries": queries,
        "sources_considered": sources_considered,
        "sources_selected": sources_selected,
        "artifacts": artifacts,
        "index_stats": index_stats,
        "warnings": warnings,
        "errors": errors,
        "summary": summary,
        "summary_citations": summary_citations,
    }


def _save_artifact(path: Path, source) -> None:
    """Save scraped content as markdown artifact."""
    content = f"""# {source.title}

**Source:** {source.final_url}
**Extracted:** {datetime.now(timezone.utc).isoformat()}
**Extractor:** {source.extractor_used}

---

{source.content}
"""
    path.write_text(content, encoding="utf-8")


async def _generate_summary(
    topic: str,
    db_path: Path,
    llm: OllamaClient,
) -> tuple[str, list[int]]:
    """Generate grounded summary with citations."""
    from research_buddy.indexer import search_vector

    # Get representative chunks for summary
    # Use a generic embedding for the topic
    topic_embedding = await llm.embed(topic)
    chunks = search_vector(db_path, topic_embedding, top_n=10)

    if not chunks:
        return "", []

    # Build context
    context_parts = []
    for chunk in chunks:
        context_parts.append(f"[CIT:{chunk['chunk_id']}] {chunk['content']}")

    context = "\n\n".join(context_parts)

    # Generate summary
    system = """You are a research summarizer. Create a concise summary of the research findings.
Use (CIT:ID) format to cite sources. Every claim should be cited.
Only use information from the provided context."""

    prompt = f"""Topic: {topic}

Context:
{context}

Write a summary with citations."""

    summary = await llm.generate(prompt, system=system, temperature=0.3)

    # Extract citation IDs
    citation_ids = [int(m) for m in re.findall(r"\(CIT:(\d+)\)", summary)]

    return summary, citation_ids
