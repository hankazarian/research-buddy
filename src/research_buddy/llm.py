"""Ollama client for LLM inference and embeddings."""

import json
from typing import Any, AsyncGenerator

import httpx

from research_buddy.config import config


class OllamaClient:
    """Client for Ollama API - chat completions and embeddings."""

    def __init__(self, host: str | None = None):
        self.host = host or config.ollama_host
        self.timeout = httpx.Timeout(300.0, connect=10.0)  # Long timeout for inference

    async def generate(
        self,
        prompt: str,
        model: str | None = None,
        system: str | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
    ) -> str:
        """
        Generate a completion from the model.

        Args:
            prompt: User prompt
            model: Model name (defaults to config.inference_model)
            system: Optional system prompt
            temperature: Sampling temperature
            max_tokens: Max tokens to generate

        Returns:
            Generated text
        """
        model = model or config.inference_model

        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature},
        }

        if max_tokens:
            payload["options"]["num_predict"] = max_tokens

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(
                f"{self.host}/api/chat",
                json=payload,
            )
            response.raise_for_status()
            data = response.json()

        return data.get("message", {}).get("content", "")

    async def generate_stream(
        self,
        prompt: str,
        model: str | None = None,
        system: str | None = None,
        temperature: float = 0.7,
    ) -> AsyncGenerator[str, None]:
        """
        Stream a completion from the model.

        Yields:
            Text chunks as they're generated
        """
        model = model or config.inference_model

        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": model,
            "messages": messages,
            "stream": True,
            "options": {"temperature": temperature},
        }

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            async with client.stream(
                "POST",
                f"{self.host}/api/chat",
                json=payload,
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if line:
                        data = json.loads(line)
                        content = data.get("message", {}).get("content", "")
                        if content:
                            yield content

    async def embed(
        self,
        text: str,
        model: str | None = None,
    ) -> list[float]:
        """
        Generate embedding for text.

        Args:
            text: Text to embed
            model: Embedding model (defaults to config.embedding_model)

        Returns:
            Embedding vector as list of floats
        """
        model = model or config.embedding_model

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(
                f"{self.host}/api/embeddings",
                json={"model": model, "prompt": text},
            )
            response.raise_for_status()
            data = response.json()

        return data.get("embedding", [])

    async def embed_batch(
        self,
        texts: list[str],
        model: str | None = None,
    ) -> list[list[float]]:
        """
        Generate embeddings for multiple texts (serial to avoid OOM).

        Args:
            texts: List of texts to embed
            model: Embedding model

        Returns:
            List of embedding vectors
        """
        embeddings = []
        for text in texts:
            embedding = await self.embed(text, model)
            embeddings.append(embedding)
        return embeddings


# Helper functions for common patterns


async def analyze_search_results(
    query: str,
    results: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Use Qwen to analyze search results and decide action.

    Returns dict with:
        - action: "refine" or "accept"
        - refined_query: new query if refining
        - selected_urls: list of selected URLs with reasons
        - rationale: explanation
    """
    client = OllamaClient()

    system = """You are a research analyst. Analyze search results and decide:
1. If results are relevant, select the best URLs and respond with action="accept"
2. If results are not relevant, suggest a better query with action="refine"

You MUST respond with valid JSON only, no other text:
{
  "action": "refine" | "accept",
  "refined_query": "new query" | null,
  "selected_urls": [{"url": "...", "title": "...", "reason": "..."}],
  "rationale": ["reason1", "reason2"]
}"""

    prompt = f"""Query: {query}

Search Results:
{json.dumps(results, indent=2)}

Analyze these results and respond with JSON."""

    response = await client.generate(prompt, system=system, temperature=0.3)

    # Try to parse JSON
    try:
        # Handle markdown code blocks
        if "```json" in response:
            response = response.split("```json")[1].split("```")[0]
        elif "```" in response:
            response = response.split("```")[1].split("```")[0]

        return json.loads(response.strip())
    except json.JSONDecodeError:
        # Fallback: accept top results
        return {
            "action": "accept",
            "refined_query": None,
            "selected_urls": [
                {"url": r["url"], "title": r["title"], "reason": "Top result"}
                for r in results[:5]
            ],
            "rationale": ["Failed to parse LLM response, using top results"],
        }


def estimate_tokens(text: str) -> int:
    """Rough token count estimate (4 chars per token)."""
    return len(text) // 4
