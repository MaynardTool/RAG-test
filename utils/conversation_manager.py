from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Generator, List, Optional

from utils.llm_provider import LLMConfig, LLMProvider

logger = logging.getLogger(__name__)


@dataclass
class ConversationResult:
    text: str
    prompt: str
    model: str
    provider: str


class ConversationManager:
    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        self.provider = LLMProvider(config)

    def generate(self, prompt: str, temperature: float, max_tokens: int) -> ConversationResult:
        text = self.provider.generate(prompt=prompt, temperature=temperature, max_tokens=max_tokens)
        return ConversationResult(text=text, prompt=prompt, model=self.config.model, provider=self.config.provider)

    def stream(self, prompt: str, temperature: float, max_tokens: int) -> Generator[str, None, None]:
        yield from self.provider.generate_stream(prompt=prompt, temperature=temperature, max_tokens=max_tokens)

    def embed(self, text: str) -> List[float]:
        return self.provider.embed(text)
