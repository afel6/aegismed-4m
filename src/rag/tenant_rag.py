"""Tenant-isolated retrieval over Qdrant for AegisMed-4M.

Owner: M3. What each method must do, and the acceptance tests that check it, are in docs/tasks/M3.md.
"""

import uuid

from qdrant_client import QdrantClient, models

from src.core.constants import SHARED
from src.core.ports import Embedder
from src.core.schemas import Document, Passage, RetrievalResult, TenantContext

DEFAULT_COLLECTION = "aegismed"
DEFAULT_K = 5
TENANT_KEY = "tenant_id"


def point_id(doc_id: str) -> str:
    """A stable Qdrant point id for a document, so indexing it again replaces it."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, doc_id))


def check_query(query: str, k: int) -> None:
    """Refuses a blank query and a negative k."""
    if not query.strip():
        raise ValueError("query must not be blank")
    if k < 0:
        raise ValueError("k must not be negative")


def query_passages(
    client: QdrantClient,
    embedder: Embedder,
    collection: str,
    query: str,
    k: int,
    query_filter: models.Filter | None = None,
) -> list[Passage]:
    """The k passages nearest to query, best first, each built from its point's payload."""
    check_query(query, k)
    if k == 0:
        return []
    vector = embedder.embed([query])[0]
    hits = client.query_points(
        collection, query=vector, query_filter=query_filter, limit=k, with_payload=True
    ).points
    return [_passage(hit.payload or {}, hit.score) for hit in hits]


def _passage(payload: dict, score: float) -> Passage:
    return Passage(
        doc_id=payload["doc_id"],
        tenant_id=payload["tenant_id"],
        text=payload["text"],
        score=float(score),
        source=payload["source"],
    )


class TenantRAG:
    """Indexes documents into one Qdrant collection and searches it for one tenant at a time.

    The tenant filter (tenant_id is SHARED or the context's tenant) is applied inside search,
    never by the caller.
    """

    def __init__(
        self, client: QdrantClient, embedder: Embedder, collection: str = DEFAULT_COLLECTION
    ) -> None:
        self._client = client
        self._embedder = embedder
        self._collection = collection

    def index(self, docs: list[Document]) -> int:
        """Embeds and stores the documents in the collection; returns how many documents were indexed."""
        if not docs:
            return 0
        self._ensure_collection()
        vectors = self._embedder.embed([doc.text for doc in docs])
        points = [
            models.PointStruct(id=point_id(doc.doc_id), vector=vector, payload=doc.model_dump())
            for doc, vector in zip(docs, vectors, strict=True)
        ]
        self._client.upsert(self._collection, points=points, wait=True)
        return len(docs)

    def search(self, ctx: TenantContext, query: str, k: int = DEFAULT_K) -> RetrievalResult:
        """The k passages most similar to query among SHARED and ctx.tenant_id documents, best first."""
        visible = models.Filter(
            must=[models.FieldCondition(key=TENANT_KEY, match=models.MatchAny(any=[SHARED, ctx.tenant_id]))]
        )
        passages = query_passages(self._client, self._embedder, self._collection, query, k, visible)
        return RetrievalResult(query=query, tenant_id=ctx.tenant_id, passages=passages)

    def _ensure_collection(self) -> None:
        if self._client.collection_exists(self._collection):
            return
        self._client.create_collection(
            self._collection,
            vectors_config=models.VectorParams(size=self._embedder.dim, distance=models.Distance.COSINE),
        )
        self._client.create_payload_index(
            self._collection,
            field_name=TENANT_KEY,
            field_schema=models.KeywordIndexParams(type=models.KeywordIndexType.KEYWORD, is_tenant=True),
        )
