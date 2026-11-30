"""Tenant-isolated retrieval over Qdrant for AegisMed-4M.

Owner: M3. What each method must do, and the acceptance tests that check it, are in docs/tasks/M3.md.
"""

from qdrant_client import QdrantClient

from src.core.ports import Embedder
from src.core.schemas import Document, RetrievalResult, TenantContext


class TenantRAG:
    """Indexes documents into one Qdrant collection and searches it for one tenant at a time.

    The tenant filter (tenant_id is SHARED or the context's tenant) is applied inside search,
    never by the caller.
    """

    def __init__(self, client: QdrantClient, embedder: Embedder, collection: str = "aegismed") -> None:
        raise NotImplementedError("M3: see docs/tasks/M3.md")

    def index(self, docs: list[Document]) -> int:
        """Embeds and stores the documents in the collection; returns how many documents were indexed."""
        raise NotImplementedError("M3: see docs/tasks/M3.md")

    def search(self, ctx: TenantContext, query: str, k: int = 5) -> RetrievalResult:
        """The k passages most similar to query among SHARED and ctx.tenant_id documents, best first."""
        raise NotImplementedError("M3: see docs/tasks/M3.md")
