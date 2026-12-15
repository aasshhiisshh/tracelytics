"""Providers: deterministic echo/fake (offline, used in tests), hash embeddings,
and real HTTP adapters for OpenAI-compatible / Ollama / Anthropic / Gemini.
Real adapters require API keys / a reachable endpoint; they are never called
in tests. HuggingFace embedding falls back to a deterministic hash embedding
when sentence-transformers is unavailable, so offline runs still work.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import struct
import urllib.error
import urllib.request

from ..errors import ProviderUnavailableError, RateLimitError
from .base import BaseEmbeddingProvider, BaseLLMProvider, BaseRerankerProvider, ModelCapabilities, Usage
from .registry import register


def hash_embedding(text: str, dim: int) -> list[float]:
    """Deterministic, offline embedding: seeded PRNG from sha256(text)."""
    seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")
    rng = random.Random(seed)
    vec = [rng.uniform(-1.0, 1.0) for _ in range(dim)]
    norm = sum(v * v for v in vec) ** 0.5 or 1.0
    return [v / norm for v in vec]


class EchoLLMProvider(BaseLLMProvider):
    capabilities = ModelCapabilities(chat=True, context_window=128000)
    provider_name = "echo"

    def generate(self, prompt: str, **kwargs) -> tuple[str, Usage]:
        text = f"Echo analysis [{self.model}]: {prompt[:120]}"
        usage = Usage(prompt_tokens=len(prompt) // 4, completion_tokens=len(text) // 4,
                      total_tokens=(len(prompt) + len(text)) // 4, model=self.model, provider="echo")
        return text, usage


class EchoEmbeddingProvider(BaseEmbeddingProvider):
    capabilities = ModelCapabilities(embedding=True, embedding_dim=384)
    provider_name = "echo"

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [hash_embedding(t, self.dim) for t in texts]


class LocalEmbeddingProvider(BaseEmbeddingProvider):
    capabilities = ModelCapabilities(embedding=True, embedding_dim=384)
    provider_name = "local"

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [hash_embedding(t, self.dim) for t in texts]


class HuggingFaceEmbeddingProvider(BaseEmbeddingProvider):
    capabilities = ModelCapabilities(embedding=True, embedding_dim=384)
    provider_name = "huggingface"

    def embed(self, texts: list[str]) -> list[list[float]]:
        # Try real sentence-transformers if installed; otherwise deterministic hash.
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
            model = SentenceTransformer(self.model)
            vecs = model.encode(texts, normalize_embeddings=True)
            out = []
            for v in vecs:
                lst = [float(x) for x in v]
                if len(lst) != self.dim:
                    # Pad/truncate to configured dim; dimension is part of identity.
                    lst = (lst + [0.0] * self.dim)[: self.dim]
                out.append(lst)
            return out
        except Exception:
            return [hash_embedding(t, self.dim) for t in texts]


class EchoRerankerProvider(BaseRerankerProvider):
    capabilities = ModelCapabilities(rerank=True)
    provider_name = "echo"

    def rerank(self, query: str, docs: list[str]) -> list[int]:
        q = set(query.lower().split())
        scored = sorted(range(len(docs)), key=lambda i: -len(q & set(docs[i].lower().split())))
        return scored


class LocalRerankerProvider(BaseRerankerProvider):
    capabilities = ModelCapabilities(rerank=True)
    provider_name = "local"

    def rerank(self, query: str, docs: list[str]) -> list[int]:
        return EchoRerankerProvider(self.model).rerank(query, docs)


def _http_post_json(url: str, payload: dict, headers: dict, timeout: float = 30.0) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json", **headers}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="ignore")
        if e.code == 429:
            raise RateLimitError(f"HTTP 429 from {url}: {body[:200]}") from e
        raise ProviderUnavailableError(f"HTTP {e.code} from {url}: {body[:200]}") from e
    except urllib.error.URLError as e:
        raise ProviderUnavailableError(f"cannot reach {url}: {e}") from e


class OpenAICompatibleLLMProvider(BaseLLMProvider):
    capabilities = ModelCapabilities(chat=True, context_window=128000)
    provider_name = "openai"

    def __init__(self, model: str, base_url: str | None = None, api_key: str | None = None, **kwargs):
        super().__init__(model, **kwargs)
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")

    def generate(self, prompt: str, **kwargs) -> tuple[str, Usage]:
        if not self.api_key:
            raise ProviderUnavailableError("OPENAI_API_KEY not set")
        data = _http_post_json(f"{self.base_url}/chat/completions",
                               {"model": self.model, "messages": [{"role": "user", "content": prompt}]},
                               {"Authorization": f"Bearer {self.api_key}"})
        choice = data["choices"][0]["message"]["content"]
        u = data.get("usage", {})
        return choice, Usage(prompt_tokens=u.get("prompt_tokens", 0), completion_tokens=u.get("completion_tokens", 0),
                             total_tokens=u.get("total_tokens", 0), model=self.model, provider="openai")


class OpenAICompatibleEmbeddingProvider(BaseEmbeddingProvider):
    provider_name = "openai"

    def embed(self, texts: list[str]) -> list[list[float]]:
        api_key = os.environ.get("OPENAI_API_KEY", "")
        if not api_key:
            raise ProviderUnavailableError("OPENAI_API_KEY not set")
        data = _http_post_json("https://api.openai.com/v1/embeddings",
                               {"model": self.model, "input": texts},
                               {"Authorization": f"Bearer {api_key}"})
        return [[float(x) for x in d["embedding"]] for d in data["data"]]


class OllamaLLMProvider(BaseLLMProvider):
    capabilities = ModelCapabilities(chat=True, context_window=128000)
    provider_name = "ollama"

    def __init__(self, model: str, base_url: str | None = None, **kwargs):
        super().__init__(model, **kwargs)
        self.base_url = (base_url or os.environ.get("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")

    def generate(self, prompt: str, **kwargs) -> tuple[str, Usage]:
        data = _http_post_json(f"{self.base_url}/api/generate",
                               {"model": self.model, "prompt": prompt, "stream": False}, {})
        text = data.get("response", "")
        return text, Usage(prompt_tokens=data.get("prompt_eval_count", 0),
                           completion_tokens=data.get("eval_count", 0),
                           total_tokens=data.get("prompt_eval_count", 0) + data.get("eval_count", 0),
                           model=self.model, provider="ollama")


class AnthropicLLMProvider(BaseLLMProvider):
    capabilities = ModelCapabilities(chat=True, context_window=200000)
    provider_name = "anthropic"

    def generate(self, prompt: str, **kwargs) -> tuple[str, Usage]:
        api_key = os.environ.get("ANTHROPIC_API_KEY", "")
        if not api_key:
            raise ProviderUnavailableError("ANTHROPIC_API_KEY not set")
        data = _http_post_json("https://api.anthropic.com/v1/messages",
                               {"model": self.model, "max_tokens": 1024,
                                "messages": [{"role": "user", "content": prompt}]},
                               {"x-api-key": api_key, "anthropic-version": "2023-06-01"})
        text = "".join(b.get("text", "") for b in data.get("content", []))
        u = data.get("usage", {})
        return text, Usage(prompt_tokens=u.get("input_tokens", 0), completion_tokens=u.get("output_tokens", 0),
                           total_tokens=u.get("input_tokens", 0) + u.get("output_tokens", 0),
                           model=self.model, provider="anthropic")


class GeminiLLMProvider(BaseLLMProvider):
    capabilities = ModelCapabilities(chat=True, vision=True, context_window=1000000)
    provider_name = "google"

    def generate(self, prompt: str, **kwargs) -> tuple[str, Usage]:
        api_key = os.environ.get("GOOGLE_API_KEY", "")
        if not api_key:
            raise ProviderUnavailableError("GOOGLE_API_KEY not set")
        data = _http_post_json(
            f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={api_key}",
            {"contents": [{"parts": [{"text": prompt}]}]}, {})
        text = ""
        for cand in data.get("candidates", []):
            for part in cand.get("content", {}).get("parts", []):
                text += part.get("text", "")
        u = data.get("usageMetadata", {})
        return text, Usage(prompt_tokens=u.get("promptTokenCount", 0),
                           completion_tokens=u.get("candidatesTokenCount", 0),
                           total_tokens=u.get("totalTokenCount", 0), model=self.model, provider="google")


# Registry wiring. "echo" and "local" are multi-kind.
register("echo", EchoLLMProvider, "llm")
register("fake", EchoLLMProvider, "llm")
register("openai", OpenAICompatibleLLMProvider, "llm")
register("openai-compatible", OpenAICompatibleLLMProvider, "llm")
register("ollama", OllamaLLMProvider, "llm")
register("vllm", OpenAICompatibleLLMProvider, "llm")
register("lm_studio", OpenAICompatibleLLMProvider, "llm")
register("anthropic", AnthropicLLMProvider, "llm")
register("google", GeminiLLMProvider, "llm")
register("gemini", GeminiLLMProvider, "llm")
register("huggingface", HuggingFaceEmbeddingProvider, "embedding")
register("local", LocalEmbeddingProvider, "embedding")
