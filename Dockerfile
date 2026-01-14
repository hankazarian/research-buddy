# ============================================================
# Research Buddy - Docker Build
# Python 3.11 + Playwright + sqlite-vec (compiled from source)
# ============================================================

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Install system dependencies including build tools for sqlite-vec
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    wget \
    git \
    gettext-base \
    libsqlite3-dev \
    libnss3 \
    libnspr4 \
    libatk1.0-0 \
    libatk-bridge2.0-0 \
    libcups2 \
    libdrm2 \
    libdbus-1-3 \
    libatspi2.0-0 \
    libxcomposite1 \
    libxdamage1 \
    libxfixes3 \
    libxrandr2 \
    libgbm1 \
    libxkbcommon0 \
    libasound2 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /tmp

# Build sqlite-vec from source (PyPI wheel has wrong arch for arm64)
RUN git clone --depth 1 --branch v0.1.6 https://github.com/asg017/sqlite-vec.git && \
    cd sqlite-vec && \
    make loadable && \
    mkdir -p /usr/local/lib/sqlite-vec && \
    cp dist/vec0.so /usr/local/lib/sqlite-vec/ && \
    cd / && rm -rf /tmp/sqlite-vec

WORKDIR /app

# Copy project files
COPY pyproject.toml README.md ./
COPY src/ ./src/

# Install dependencies (skip broken sqlite-vec wheel)
RUN pip install typer[all] httpx trafilatura playwright html2text rich
RUN pip install -e . --no-deps

# Create sqlite_vec shim module pointing to our compiled extension
RUN mkdir -p /usr/local/lib/python3.11/site-packages/sqlite_vec && \
    echo 'def loadable_path(): return "/usr/local/lib/sqlite-vec/vec0"' > /usr/local/lib/python3.11/site-packages/sqlite_vec/__init__.py && \
    echo 'def load(conn): conn.load_extension(loadable_path())' >> /usr/local/lib/python3.11/site-packages/sqlite_vec/__init__.py

# Install Playwright browsers
RUN playwright install chromium
RUN playwright install-deps chromium

# Create research directory
RUN mkdir -p /app/research

# Set default environment variables
ENV RESEARCH_HOME=/app/research \
    OLLAMA_HOST=http://host.docker.internal:11434 \
    PLAYWRIGHT_ENABLED=true

ENTRYPOINT ["research"]
CMD ["--help"]
