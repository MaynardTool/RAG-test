from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from uuid import uuid4

import chromadb
from chromadb.config import Settings
from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    text: str
    metadata: Dict[str, str]
    score: float


class VectorStoreManager:
    """ChromaDB wrapper with optional hybrid search and BM25 cache."""
    def __init__(self, persist_directory: str = "./vector_db") -> None:
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(anonymized_telemetry=False),
        )
        self._bm25_cache: Dict[str, Tuple[BM25Okapi, List[str], List[Dict[str, str]], List[str]]] = {}

    def create_collection(self, notebook_id: int):
        return self.client.get_or_create_collection(name=f"notebook_{notebook_id}")

    def add_documents(self, collection_name: str, chunks: List[Dict], embeddings: Optional[List[List[float]]] = None) -> None:
        if not chunks:
            return
        collection = self.client.get_or_create_collection(collection_name)
        ids = [chunk["chunk_id"] for chunk in chunks]
        documents = [chunk["text"] for chunk in chunks]
        metadatas = [chunk["metadata"] for chunk in chunks]
        if embeddings is not None:
            collection.add(ids=ids, documents=documents, metadatas=metadatas, embeddings=embeddings)
        else:
            collection.add(ids=ids, documents=documents, metadatas=metadatas)
        if collection_name in self._bm25_cache:
            del self._bm25_cache[collection_name]

    def search(
        self,
        collection_name: str,
        query: str,
        n_results: int = 5,
        filters: Optional[Dict] = None,
        query_embedding: Optional[List[float]] = None,
    ) -> List[SearchResult]:
        collection = self.client.get_or_create_collection(collection_name)
        if query_embedding is not None:
            result = collection.query(query_embeddings=[query_embedding], n_results=n_results, where=filters)
        else:
            result = collection.query(query_texts=[query], n_results=n_results, where=filters)
        return self._to_results(result)

    def search_hybrid(
        self,
        collection_name: str,
        query: str,
        n_results: int,
        hybrid_weight: float,
        filters: Optional[Dict] = None,
        query_embedding: Optional[List[float]] = None,
    ) -> List[SearchResult]:
        vector_results = self.search(
            collection_name,
            query,
            n_results=n_results * 2,
            filters=filters,
            query_embedding=query_embedding,
        )
        keyword_results = self._bm25_search(collection_name, query, n_results=n_results * 2, filters=filters)
        combined = self._merge_scores(vector_results, keyword_results, hybrid_weight)
        return combined[:n_results]

    def delete_collection(self, collection_name: str) -> None:
        self.client.delete_collection(name=collection_name)
        self._bm25_cache.pop(collection_name, None)

    def _to_results(self, result: dict) -> List[SearchResult]:
        docs = result.get("documents", [[]])[0]
        metas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]
        results: List[SearchResult] = []
        for doc, meta, dist in zip(docs, metas, distances):
            score = 1.0 - dist if dist is not None else 0.0
            results.append(SearchResult(text=doc, metadata=meta, score=score))
        return results

    def _bm25_search(
        self, collection_name: str, query: str, n_results: int, filters: Optional[Dict] = None
    ) -> List[SearchResult]:
        bm25, texts, metas, ids = self._get_bm25_index(collection_name)
        if not texts:
            return []
        tokenized_query = query.lower().split()
        scores = bm25.get_scores(tokenized_query)
        ranked = sorted(zip(scores, texts, metas, ids), key=lambda x: x[0], reverse=True)
        if filters:
            ranked = [item for item in ranked if self._match_filters(item[2], filters)]
        ranked = ranked[:n_results]
        results = []
        for score, text, meta, _ in ranked:
            results.append(SearchResult(text=text, metadata=meta, score=float(score)))
        return results

    def _get_bm25_index(self, collection_name: str) -> Tuple[BM25Okapi, List[str], List[Dict[str, str]], List[str]]:
        if collection_name in self._bm25_cache:
            return self._bm25_cache[collection_name]
        collection = self.client.get_or_create_collection(collection_name)
        data = collection.get()
        docs = data.get("documents", [])
        metas = data.get("metadatas", [])
        ids = data.get("ids", [])
        tokenized = [doc.lower().split() for doc in docs]
        bm25 = BM25Okapi(tokenized) if docs else BM25Okapi([[]])
        self._bm25_cache[collection_name] = (bm25, docs, metas, ids)
        return bm25, docs, metas, ids

    def _merge_scores(
        self,
        vector_results: List[SearchResult],
        keyword_results: List[SearchResult],
        hybrid_weight: float,
    ) -> List[SearchResult]:
        combined: Dict[str, SearchResult] = {}
        max_v = max([r.score for r in vector_results], default=1.0)
        max_k = max([r.score for r in keyword_results], default=1.0)

        for r in vector_results:
            key = self._key(r.metadata)
            combined[key] = SearchResult(
                text=r.text,
                metadata=r.metadata,
                score=(r.score / max_v) * hybrid_weight,
            )

        for r in keyword_results:
            key = self._key(r.metadata)
            if key in combined:
                combined[key].score += (r.score / max_k) * (1 - hybrid_weight)
            else:
                combined[key] = SearchResult(
                    text=r.text,
                    metadata=r.metadata,
                    score=(r.score / max_k) * (1 - hybrid_weight),
                )

        return sorted(combined.values(), key=lambda x: x.score, reverse=True)

    @staticmethod
    def _key(metadata: Dict[str, str]) -> str:
        return json.dumps(metadata, sort_keys=True)

    @staticmethod
    def _match_filters(metadata: Dict[str, str], filters: Dict) -> bool:
        for key, value in filters.items():
            if str(metadata.get(key)) != str(value):
                return False
        return True

    @staticmethod
    def make_chunk(text: str, metadata: Dict[str, str]) -> Dict:
        return {
            "chunk_id": metadata.get("chunk_id", str(uuid4())),
            "text": text,
            "metadata": metadata,
        }
