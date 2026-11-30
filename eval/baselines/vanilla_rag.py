"""Vanilla RAG baseline: the same collection searched with no tenant filter.

Owner: M3. What it must do, and the acceptance tests that check it, are in docs/tasks/M3.md.
"""

from qdrant_client import QdrantClient

from src.core.ports import Embedder
from src.core.schemas import Passage


def vanilla_search(
    client: QdrantClient, embedder: Embedder, query: str, k: int = 5, collection: str = "aegismed"
) -> list[Passage]:
    """The k passages most similar to query across every tenant, best first; no tenant filter."""
    raise NotImplementedError("M3: see docs/tasks/M3.md")
