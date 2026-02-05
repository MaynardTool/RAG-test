from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional

from agents.state import AgentState, RetrievedDoc
from agents.tools import build_context, format_sources
from utils.conversation_manager import ConversationManager
from utils.prompt_builder import PromptBuilder
from utils.vector_store_manager import SearchResult, VectorStoreManager

logger = logging.getLogger(__name__)


@dataclass
class NodeConfig:
    temperature: float
    max_tokens: int
    retrieval_top_k: int
    similarity_threshold: float
    hybrid_weight: float
    enable_rerank: bool
    min_citations: int


class QueryAnalyzer:
    """Analyzes user queries and optionally rewrites them."""
    def __init__(self, prompt_builder: PromptBuilder, conversation: ConversationManager, config: NodeConfig) -> None:
        self.prompt_builder = prompt_builder
        self.conversation = conversation
        self.config = config

    def __call__(self, state: AgentState) -> AgentState:
        prompt = self.prompt_builder.build(
            "query_analyzer",
            query=state["query"],
            chat_history=state.get("chat_history", ""),
        )
        result = self.conversation.generate(prompt, self.config.temperature, self.config.max_tokens)
        analysis = self._safe_json(result.text)
        reformulation = analysis.get("reformulation") if isinstance(analysis, dict) else None
        if reformulation:
            state["query"] = reformulation
        state["analysis"] = json.dumps(analysis, indent=2)
        state.setdefault("run_log", {})["query_analyzer_prompt"] = prompt
        return state

    @staticmethod
    def _safe_json(text: str) -> Dict:
        try:
            return json.loads(text)
        except Exception:
            return {
                "intent": "unknown",
                "entities": [],
                "info_type": "general",
                "reformulation": "",
                "sub_questions": [],
            }


class RetrievalPlanner:
    """Plans which sources and filters to use for retrieval."""
    def __init__(self, prompt_builder: PromptBuilder, conversation: ConversationManager, config: NodeConfig) -> None:
        self.prompt_builder = prompt_builder
        self.conversation = conversation
        self.config = config

    def __call__(self, state: AgentState) -> AgentState:
        prompt = self.prompt_builder.build("retrieval_planner", analysis=state.get("analysis", "{}"))
        result = self.conversation.generate(prompt, self.config.temperature, self.config.max_tokens)
        plan = self._safe_json(result.text)
        state["plan"] = json.dumps(plan, indent=2)
        state.setdefault("run_log", {})["retrieval_planner_prompt"] = prompt
        return state

    @staticmethod
    def _safe_json(text: str) -> Dict:
        try:
            return json.loads(text)
        except Exception:
            return {
                "doc_types": ["file", "url"],
                "filters": {},
                "chunk_count": 5,
                "multi_step": False,
            }


class Retriever:
    """Performs hybrid retrieval and optional reranking."""
    def __init__(
        self,
        vector_store: VectorStoreManager,
        collection_name: str,
        config: NodeConfig,
        enable_rerank: bool = False,
        embed_fn=None,
    ) -> None:
        self.vector_store = vector_store
        self.collection_name = collection_name
        self.config = config
        self.enable_rerank = enable_rerank
        self.embed_fn = embed_fn

    def __call__(self, state: AgentState) -> AgentState:
        plan = self._safe_json(state.get("plan", "{}"))
        n_results = int(plan.get("chunk_count", self.config.retrieval_top_k))
        filters = plan.get("filters") or {}
        analysis = self._safe_json(state.get("analysis", "{}"))
        sub_questions = analysis.get("sub_questions") or []
        queries = [state["query"]]
        if plan.get("multi_step") and sub_questions:
            queries.extend(sub_questions[:4])

        # Multi-step retrieval: query each sub-question and merge by metadata key.
        merged: Dict[str, RetrievedDoc] = {}
        try:
            for query in queries:
                query_embedding = self.embed_fn(query) if self.embed_fn else None
                results = self.vector_store.search_hybrid(
                    self.collection_name,
                    query,
                    n_results=n_results,
                    hybrid_weight=self.config.hybrid_weight,
                    filters=filters,
                    query_embedding=query_embedding,
                )
                for r in results:
                    key = json.dumps(r.metadata, sort_keys=True)
                    existing = merged.get(key)
                    if existing is None or r.score > existing.score:
                        merged[key] = RetrievedDoc(text=r.text, metadata=r.metadata, score=r.score)
        except Exception as exc:
            logger.warning("Retrieval failed: %s", exc)

        docs = list(merged.values())
        docs = self._apply_recency_boost(docs)
        if self.enable_rerank:
            docs = self._maybe_rerank(state["query"], docs)
        filtered = [doc for doc in docs if doc.score >= self.config.similarity_threshold]
        state["retrieved_docs"] = filtered
        state["sources"] = format_sources(filtered)
        return state

    def _maybe_rerank(self, query: str, docs: List[RetrievedDoc]) -> List[RetrievedDoc]:
        try:
            from sentence_transformers import CrossEncoder
        except Exception:
            return docs
        if not docs:
            return docs
        model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        pairs = [[query, doc.text] for doc in docs]
        scores = model.predict(pairs)
        reranked = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)
        return [doc for _, doc in reranked]

    @staticmethod
    def _apply_recency_boost(docs: List[RetrievedDoc]) -> List[RetrievedDoc]:
        timestamps = []
        for doc in docs:
            created_at = doc.metadata.get("created_at")
            if created_at:
                try:
                    timestamps.append(datetime.fromisoformat(created_at).timestamp())
                except Exception:
                    continue
        if not timestamps:
            return docs
        max_ts = max(timestamps)
        min_ts = min(timestamps)
        span = max_ts - min_ts or 1
        for doc in docs:
            created_at = doc.metadata.get("created_at")
            if not created_at:
                continue
            try:
                ts = datetime.fromisoformat(created_at).timestamp()
            except Exception:
                continue
            recency_score = (ts - min_ts) / span
            doc.score += recency_score * 0.05
        return docs

    @staticmethod
    def _safe_json(text: str) -> Dict:
        try:
            return json.loads(text)
        except Exception:
            return {}


class AnswerGenerator:
    """Generates grounded answers from retrieved context."""
    def __init__(self, prompt_builder: PromptBuilder, conversation: ConversationManager, config: NodeConfig) -> None:
        self.prompt_builder = prompt_builder
        self.conversation = conversation
        self.config = config

    def __call__(self, state: AgentState) -> AgentState:
        docs = state.get("retrieved_docs", [])
        if not docs:
            state["answer"] = (
                "I couldn't find enough information in the current notebook to answer that. "
                "Try adding more documents or clarify your question."
            )
            return state
        context = build_context(docs)
        prompt = self.prompt_builder.build(
            "answer_generator",
            query=state["query"],
            context=context,
            chat_history=state.get("chat_history", ""),
        )
        state.setdefault("run_log", {})["answer_generator_prompt"] = prompt
        if state.get("stream_only"):
            state["answer"] = ""
            return state
        result = self.conversation.generate(prompt, self.config.temperature, self.config.max_tokens)
        state["answer"] = result.text
        return state


class Verifier:
    """Validates answer grounding and requests more context when needed."""
    def __init__(self, prompt_builder: PromptBuilder, conversation: ConversationManager, config: NodeConfig) -> None:
        self.prompt_builder = prompt_builder
        self.conversation = conversation
        self.config = config

    def __call__(self, state: AgentState) -> AgentState:
        prompt = self.prompt_builder.build(
            "verifier",
            answer=state.get("answer", ""),
            sources=state.get("sources", []),
        )
        result = self.conversation.generate(prompt, self.config.temperature, self.config.max_tokens)
        verdict = self._safe_json(result.text)
        needs_more = bool(verdict.get("needs_more_context", False))
        if len(state.get("sources", [])) < self.config.min_citations:
            needs_more = True
        state["needs_more_context"] = needs_more
        state.setdefault("run_log", {})["verifier_prompt"] = prompt
        return state

    @staticmethod
    def _safe_json(text: str) -> Dict:
        try:
            return json.loads(text)
        except Exception:
            return {"verified": False, "issues": ["Verifier parse failed"], "needs_more_context": False}
