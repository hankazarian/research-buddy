# Research Buddy

> Local-first CLI for automated deep-dive research with grounded citations.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Features

- 🔍 **Brave Search** integration with 24hr caching
- 🤖 **Qwen analysis** via Ollama for intelligent query refinement (max 3 iterations)
- 📄 **Tiered scraping** — Trafilatura (fast) + Playwright fallback (JS-heavy sites)
- 🧠 **Hybrid retrieval** — Vector similarity + FTS5 BM25 with RRF fusion
- 📝 **Strict citations** using `(CIT:ID)` format mapped to source chunks
- 💾 **Portable sessions** — SQLite + sqlite-vec, no external database needed

## Quick Start

### Docker (Recommended)

```bash
# Clone repository
git clone https://github.com/hankazarian/research-buddy.git
cd research-buddy

# Configure environment
cp .env.example .env
# Edit .env with your BRAVE_API_KEY and INFERENCE_MODEL

# Build
docker build -t research-buddy:latest .

# Verify setup
docker run --rm --env-file .env research-buddy:latest doctor

# Research a topic
docker run --rm --env-file .env -v ./research:/app/research \
  research-buddy:latest query "your research topic"

# Ask questions
docker run --rm --env-file .env -v ./research:/app/research \
  research-buddy:latest ask "your question" --session <topic-slug>
```

### Local Installation

Requires Python 3.11+, Ollama running locally.

```bash
pip install -e .
playwright install chromium

export BRAVE_API_KEY="your-key"
export INFERENCE_MODEL="qwen2.5:7b-instruct"  # Your Ollama model

research doctor
research query "topic to investigate"
research ask "question about the topic"
```

## Prerequisites

- **Ollama** with models:
  - Inference: `qwen2.5:instruct` (or compatible)
  - Embeddings: `nomic-embed-text`
- **Brave Search API key** — [Get one here](https://brave.com/search/api/)

```bash
ollama pull qwen2.5:7b-instruct
ollama pull nomic-embed-text
```

## Commands

| Command | Description |
|---------|-------------|
| `research doctor` | Verify prerequisites and environment |
| `research query "<topic>"` | Build research session (search → analyze → scrape → index) |
| `research ask "<question>"` | Answer questions with hybrid retrieval + citations |
| `research session list` | List all sessions |
| `research session show <slug>` | Show session details |
| `research session delete <slug>` | Delete a session |
| `research session export <slug>` | Export as zip archive |
| `research session import <zip>` | Import from zip archive |

All commands support `--json` for machine-readable output.

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `BRAVE_API_KEY` | *required* | Brave Search API key |
| `INFERENCE_MODEL` | `qwen2.5:instruct` | Ollama inference model name |
| `EMBEDDING_MODEL` | `nomic-embed-text` | Ollama embedding model name |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama server URL |
| `RESEARCH_HOME` | `./research` | Base directory for sessions |
| `PLAYWRIGHT_ENABLED` | `true` | Enable Playwright fallback |

## Architecture

```
research query "topic"
    │
    ├─► Brave Search (cached 24hr)
    │       │
    │       ▼
    ├─► Qwen Analyzer ──► Refine loop (max 3)
    │       │
    │       ▼
    ├─► Trafilatura ──► Playwright fallback
    │       │
    │       ▼
    ├─► Chunker (1000 chars, 200 overlap)
    │       │
    │       ▼
    ├─► Embeddings (nomic-embed-text, 768d)
    │       │
    │       ▼
    └─► sqlite-vec + FTS5 Index
            │
            ▼
research ask "question"
    │
    ├─► Hybrid retrieval (Vector + FTS5)
    │       │
    │       ▼
    ├─► RRF Fusion (k=60)
    │       │
    │       ▼
    └─► Qwen Answer with (CIT:ID) citations
```

## Data Layout

```
./research/
├── cache.db                    # Global search cache (24hr TTL)
└── sessions/<topic-slug>/
    ├── session.db              # Sources, chunks, vectors, FTS
    └── artifacts/*.md          # Markdown per source
```

## JSON Contracts

### `research query` Output
```json
{
  "session_id": "uuid",
  "topic": "original query",
  "topic_slug": "url-safe-slug",
  "status": "complete",
  "queries": [{"query": "...", "type": "initial|refinement"}],
  "sources_considered": [...],
  "sources_selected": [...],
  "artifacts": [{"artifact_id": "a1", "path": "...", "source_url": "..."}],
  "index_stats": {"sources_scraped": 4, "chunks_created": 24},
  "summary": "Generated summary with (CIT:ID) citations",
  "warnings": [],
  "errors": []
}
```

### `research ask` Output
```json
{
  "session": "topic-slug",
  "question": "user question",
  "answer": "Answer with (CIT:ID) citations",
  "citations": [
    {"chunk_id": 17, "source_url": "...", "title": "...", "artifact_path": "..."}
  ],
  "retrieval": {"vector_top_n": 20, "fts_top_n": 20, "fusion": {"method": "rrf", "k": 60}}
}
```

## Technology Stack

| Component | Technology |
|-----------|------------|
| CLI Framework | Typer |
| HTTP Client | httpx (async) |
| Search API | Brave Search |
| LLM Runtime | Ollama |
| Vector Store | sqlite-vec |
| Keyword Search | SQLite FTS5 |
| Content Extraction | Trafilatura + Playwright |
| Fusion Algorithm | Reciprocal Rank Fusion (RRF) |

## License

MIT

## Author

Built with 🤖 by [hankazarian](https://github.com/hankazarian)
