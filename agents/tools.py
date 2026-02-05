from __future__ import annotations

from typing import Dict, List

from agents.state import RetrievedDoc


def build_context(docs: List[RetrievedDoc]) -> str:
    blocks = []
    for doc in docs:
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "N/A")
        chunk = doc.metadata.get("chunk_index", "N/A")
        blocks.append(
            f"[Source: {source}, Page: {page}, Chunk: {chunk}]\n{doc.text}"
        )
    return "\n\n".join(blocks)


def format_sources(docs: List[RetrievedDoc]) -> List[Dict[str, str]]:
    sources = []
    for doc in docs:
        sources.append(
            {
                "source": doc.metadata.get("source", "unknown"),
                "page": str(doc.metadata.get("page", "N/A")),
                "chunk_index": str(doc.metadata.get("chunk_index", "N/A")),
                "score": f"{doc.score:.3f}",
            }
        )
    return sources
