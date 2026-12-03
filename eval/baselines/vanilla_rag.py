"""Vanilla RAG baseline: the same collection searched with no tenant filter.

Owner: M3. What it must do, and the acceptance tests that check it, are in docs/tasks/M3.md.
"""

from qdrant_client import QdrantClient

from src.core.ports import Embedder
from src.core.schemas import Passage
from src.rag.tenant_rag import DEFAULT_COLLECTION, DEFAULT_K, query_passages


def vanilla_search(
    client: QdrantClient,
    embedder: Embedder,
    query: str,
    k: int = DEFAULT_K,
    collection: str = DEFAULT_COLLECTION,
) -> list[Passage]:
    """The k passages most similar to query across every tenant, best first; no tenant filter."""
    return query_passages(client, embedder, collection, query, k)
