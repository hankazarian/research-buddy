"""Doctor command - prerequisite checks."""

import subprocess
from typing import Any

import httpx

from research_buddy.config import config
from research_buddy.db import check_fts5_support, check_sqlite_vec_support


def run_doctor_checks() -> dict[str, Any]:
    """Run all prerequisite checks and return results."""
    checks = []

    # 1. Ollama reachable
    ollama_check = check_ollama()
    checks.append(ollama_check)

    # 2. Required models available
    if ollama_check["passed"]:
        checks.append(check_model(config.inference_model, "Inference model"))
        checks.append(check_model(config.embedding_model, "Embedding model"))
    else:
        checks.append({
            "name": f"Model: {config.inference_model}",
            "passed": False,
            "message": "Skipped (Ollama not reachable)",
        })
        checks.append({
            "name": f"Model: {config.embedding_model}",
            "passed": False,
            "message": "Skipped (Ollama not reachable)",
        })

    # 3. SQLite FTS5 support
    checks.append({
        "name": "SQLite FTS5",
        "passed": check_fts5_support(),
        "message": "" if check_fts5_support() else "FTS5 not available in SQLite",
    })

    # 4. sqlite-vec support
    checks.append({
        "name": "sqlite-vec",
        "passed": check_sqlite_vec_support(),
        "message": "" if check_sqlite_vec_support() else "sqlite-vec failed to load",
    })

    # 5. Playwright (conditional)
    if config.playwright_enabled:
        checks.append(check_playwright())
    else:
        checks.append({
            "name": "Playwright",
            "passed": True,
            "message": "Disabled via PLAYWRIGHT_ENABLED=false",
        })

    # 6. Brave API key
    checks.append({
        "name": "Brave API Key",
        "passed": bool(config.brave_api_key),
        "message": "" if config.brave_api_key else "BRAVE_API_KEY not set",
    })

    all_passed = all(c["passed"] for c in checks)

    return {
        "all_passed": all_passed,
        "checks": checks,
    }


def check_ollama() -> dict[str, Any]:
    """Check if Ollama is reachable."""
    try:
        response = httpx.get(f"{config.ollama_host}/api/tags", timeout=5.0)
        if response.status_code == 200:
            return {"name": "Ollama", "passed": True, "message": config.ollama_host}
        return {
            "name": "Ollama",
            "passed": False,
            "message": f"HTTP {response.status_code}",
        }
    except httpx.RequestError as e:
        return {"name": "Ollama", "passed": False, "message": str(e)}


def check_model(model_name: str, label: str) -> dict[str, Any]:
    """Check if a specific model is available in Ollama."""
    try:
        response = httpx.get(f"{config.ollama_host}/api/tags", timeout=5.0)
        if response.status_code == 200:
            data = response.json()
            models = [m["name"] for m in data.get("models", [])]

            # Check for exact match or prefix match (e.g., "qwen2.5:instruct" matches "qwen2.5:instruct")
            for m in models:
                if m == model_name or m.startswith(model_name.split(":")[0]):
                    return {
                        "name": f"{label}: {model_name}",
                        "passed": True,
                        "message": f"Found: {m}",
                    }

            return {
                "name": f"{label}: {model_name}",
                "passed": False,
                "message": f"Not found. Available: {', '.join(models[:5])}",
            }
        return {
            "name": f"{label}: {model_name}",
            "passed": False,
            "message": f"HTTP {response.status_code}",
        }
    except httpx.RequestError as e:
        return {"name": f"{label}: {model_name}", "passed": False, "message": str(e)}


def check_playwright() -> dict[str, Any]:
    """Check if Playwright Chromium is installed."""
    try:
        result = subprocess.run(
            ["playwright", "install", "--dry-run", "chromium"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        # If dry-run shows nothing to install, it's already installed
        if "chromium" not in result.stdout.lower() or result.returncode == 0:
            return {"name": "Playwright Chromium", "passed": True, "message": "Installed"}
        return {
            "name": "Playwright Chromium",
            "passed": False,
            "message": "Run: playwright install chromium",
        }
    except FileNotFoundError:
        return {
            "name": "Playwright Chromium",
            "passed": False,
            "message": "playwright CLI not found",
        }
    except subprocess.TimeoutExpired:
        return {
            "name": "Playwright Chromium",
            "passed": False,
            "message": "Check timed out",
        }
