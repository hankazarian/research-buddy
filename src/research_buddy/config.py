"""Configuration management for Research Buddy."""

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Config:
    """Application configuration from environment variables."""

    brave_api_key: str = field(default_factory=lambda: os.getenv("BRAVE_API_KEY", ""))
    ollama_host: str = field(
        default_factory=lambda: os.getenv("OLLAMA_HOST", "http://localhost:11434")
    )
    research_home: Path = field(
        default_factory=lambda: Path(os.getenv("RESEARCH_HOME", "./research"))
    )
    playwright_enabled: bool = field(
        default_factory=lambda: os.getenv("PLAYWRIGHT_ENABLED", "true").lower() == "true"
    )
    http_timeout: int = field(
        default_factory=lambda: int(os.getenv("HTTP_TIMEOUT_SECS", "30"))
    )

    # Operational constraints
    trafilatura_concurrency: int = 10
    playwright_concurrency: int = 2
    domain_throttle_secs: float = 1.0
    llm_concurrency: int = 1
    page_timeout_secs: int = 30
    max_page_size_bytes: int = 10 * 1024 * 1024  # 10 MB
    max_extracted_chars: int = 200_000

    # Chunking
    chunk_size: int = 1000
    chunk_overlap: int = 200

    # Retrieval
    context_budget_ratio: float = 0.4
    context_chunk_cap: int = 12
    vector_top_n: int = 20
    fts_top_n: int = 20
    rrf_k: int = 60

    # Models
    inference_model: str = field(
        default_factory=lambda: os.getenv("INFERENCE_MODEL", "qwen2.5:instruct")
    )
    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
    )
    embedding_dim: int = 768

    @property
    def cache_db_path(self) -> Path:
        """Global search cache database."""
        return self.research_home / "cache.db"

    @property
    def sessions_dir(self) -> Path:
        """Directory containing all research sessions."""
        return self.research_home / "sessions"

    def session_dir(self, topic_slug: str) -> Path:
        """Directory for a specific session."""
        return self.sessions_dir / topic_slug

    def ensure_dirs(self) -> None:
        """Create required directories if they don't exist."""
        self.research_home.mkdir(parents=True, exist_ok=True)
        self.sessions_dir.mkdir(parents=True, exist_ok=True)


# Global config instance
config = Config()
