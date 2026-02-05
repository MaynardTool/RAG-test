from __future__ import annotations

import os
import json
from dataclasses import dataclass
from typing import Dict, Generator, List, Optional

import requests

try:
    from openai import OpenAI
except Exception:  # pragma: no cover - optional import
    OpenAI = None

try:
    import google.generativeai as genai
except Exception:  # pragma: no cover - optional import
    genai = None


@dataclass
class LLMConfig:
    """Configuration for a single LLM provider and model."""
    provider: str
    model: str
    api_key: Optional[str]
    base_url: Optional[str] = None
    embedding_model: Optional[str] = None


class LLMProvider:
    """Unified interface for text generation and embeddings across providers."""
    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        self.provider = config.provider.lower()
        self.model = config.model
        self.api_key = config.api_key
        self.base_url = config.base_url
        self.embedding_model = config.embedding_model

        self._openai_client = None
        if self.provider in {"openai", "openrouter", "cerebras"}:
            if OpenAI is None:
                raise ImportError("openai package is required for this provider")
            self._openai_client = OpenAI(api_key=self.api_key, base_url=self.base_url)

        if self.provider == "gemini":
            if genai is None:
                raise ImportError("google-generativeai package is required for Gemini")
            if self.api_key:
                genai.configure(api_key=self.api_key)

    def generate(self, prompt: str, temperature: float = 0.7, max_tokens: int = 1024) -> str:
        if self.provider in {"openai", "openrouter", "cerebras"}:
            params = {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            try:
                response = self._openai_client.chat.completions.create(**params)
            except Exception as exc:
                err = str(exc)
                if "temperature" in err and "default (1)" in err:
                    params.pop("temperature", None)
                    response = self._openai_client.chat.completions.create(**params)
                elif "max_completion_tokens" in err or "Unsupported parameter: 'max_tokens'" in err:
                    params.pop("max_tokens", None)
                    params["max_completion_tokens"] = max_tokens
                    response = self._openai_client.chat.completions.create(**params)
                else:
                    raise
            return response.choices[0].message.content or ""

        if self.provider == "ollama":
            return self._ollama_generate(prompt, temperature)

        if self.provider == "gemini":
            model = genai.GenerativeModel(self.model)
            response = model.generate_content(prompt)
            return response.text or ""

        raise ValueError(f"Unsupported provider: {self.provider}")

    def generate_stream(self, prompt: str, temperature: float = 0.7, max_tokens: int = 1024) -> Generator[str, None, None]:
        if self.provider in {"openai", "openrouter", "cerebras"}:
            params = {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": True,
            }
            try:
                stream = self._openai_client.chat.completions.create(**params)
            except Exception as exc:
                err = str(exc)
                if "temperature" in err and "default (1)" in err:
                    params.pop("temperature", None)
                    stream = self._openai_client.chat.completions.create(**params)
                elif "max_completion_tokens" in err or "Unsupported parameter: 'max_tokens'" in err:
                    params.pop("max_tokens", None)
                    params["max_completion_tokens"] = max_tokens
                    stream = self._openai_client.chat.completions.create(**params)
                else:
                    raise
            for chunk in stream:
                if chunk.choices and chunk.choices[0].delta:
                    token = chunk.choices[0].delta.content or ""
                    if token:
                        yield token
            return

        if self.provider == "ollama":
            yield from self._ollama_generate_stream(prompt, temperature)
            return

        if self.provider == "gemini":
            model = genai.GenerativeModel(self.model)
            response = model.generate_content(prompt, stream=True)
            for chunk in response:
                if chunk.text:
                    yield chunk.text
            return

        raise ValueError(f"Unsupported provider: {self.provider}")

    def embed(self, text: str) -> List[float]:
        if self.provider in {"openai"}:
            model = self.embedding_model or "text-embedding-3-small"
            response = self._openai_client.embeddings.create(model=model, input=text)
            return response.data[0].embedding

        if self.provider in {"openrouter", "cerebras"}:
            # Many OpenAI-compatible providers do not expose embeddings. Fallback to OpenAI if available.
            openai_key = os.getenv("OPENAI_API_KEY")
            if openai_key:
                if OpenAI is None:
                    raise ImportError("openai package is required for embedding fallback")
                openai_client = OpenAI(api_key=openai_key, base_url="https://api.openai.com/v1")
                model = self.embedding_model or "text-embedding-3-small"
                response = openai_client.embeddings.create(model=model, input=text)
                return response.data[0].embedding
            raise ValueError(
                "Embeddings are not supported by this provider. Set OPENAI_API_KEY or use Ollama/Gemini."
            )

        if self.provider == "ollama":
            model = self.embedding_model or "nomic-embed-text"
            return self._ollama_embed(text, model)

        if self.provider == "gemini":
            model = self.embedding_model or "text-embedding-004"
            response = genai.embed_content(model=model, content=text)
            return response["embedding"]

        raise ValueError(f"Unsupported provider: {self.provider}")

    def _ollama_generate(self, prompt: str, temperature: float) -> str:
        payload = {
            "model": self.model,
            "prompt": prompt,
            "options": {"temperature": temperature},
            "stream": False,
        }
        response = requests.post(f"{self.base_url}/api/generate", json=payload, timeout=120)
        response.raise_for_status()
        try:
            data = response.json()
            return data.get("response", "")
        except Exception:
            # Ollama may return NDJSON even when stream=False; take the first line.
            first_line = response.text.splitlines()[0] if response.text else "{}"
            try:
                data = json.loads(first_line)
            except Exception:
                return ""
            return data.get("response", "")

    def _ollama_generate_stream(self, prompt: str, temperature: float) -> Generator[str, None, None]:
        payload = {"model": self.model, "prompt": prompt, "stream": True, "options": {"temperature": temperature}}
        response = requests.post(f"{self.base_url}/api/generate", json=payload, stream=True, timeout=120)
        response.raise_for_status()
        for line in response.iter_lines():
            if not line:
                continue
            try:
                data = json.loads(line.decode("utf-8"))
            except Exception:
                continue
            token = data.get("response")
            if token:
                yield token
            if data.get("done"):
                break

    def _ollama_embed(self, text: str, model: str) -> List[float]:
        payload = {"model": model, "prompt": text}
        # Ollama changed the embeddings endpoint from /api/embeddings to /api/embed in newer versions.
        response = requests.post(f"{self.base_url}/api/embeddings", json=payload, timeout=120)
        if response.status_code == 404:
            response = requests.post(f"{self.base_url}/api/embed", json=payload, timeout=120)
        response.raise_for_status()
        data = response.json()
        return data.get("embedding", [])


def get_env_key(provider: str) -> Optional[str]:
    env_map = {
        "openai": "OPENAI_API_KEY",
        "openrouter": "OPENROUTER_API_KEY",
        "cerebras": "CEREBRAS_API_KEY",
        "gemini": "GEMINI_API_KEY",
    }
    return os.getenv(env_map.get(provider.lower(), ""))
