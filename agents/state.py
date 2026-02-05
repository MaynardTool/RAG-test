from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, TypedDict


@dataclass
class RetrievedDoc:
    text: str
    metadata: Dict[str, str]
    score: float


class AgentState(TypedDict, total=False):
    query: str
    chat_history: str
    analysis: str
    plan: str
    retrieved_docs: List[RetrievedDoc]
    answer: str
    sources: List[Dict[str, str]]
    needs_more_context: bool
    run_log: Dict[str, str]
    stream_only: bool
