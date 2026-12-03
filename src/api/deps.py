"""The parts behind the endpoints, built once when the gateway starts.

A part that cannot be built is None, "not ready", and the others are built all the same.
"""

import logging
from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING

from src.core.pii import Redactor
from src.core.ports import LLMClient
from src.core.rows import tenant_rows
from src.core.settings import Settings
from src.core.sql_runner import make_run_sql
from src.pipeline.supervisor import Deps

if TYPE_CHECKING:
    from src.atlaskv.context import KnowledgeContext
    from src.rag.tenant_rag import TenantRAG
    from src.rdl.predict import Predictor

log = logging.getLogger(__name__)

# A stopped Qdrant fails after this many seconds instead of hanging the request.
QDRANT_TIMEOUT_S = 10


def build_deps(settings: Settings, llm: LLMClient, redactor: Redactor) -> Deps:
    """The parts of the configured service; nothing is asked of a server or a database."""
    return Deps(
        llm=llm,
        run_sql=make_run_sql(settings.POSTGRES_URL),
        rag=_part("retrieval", lambda: _rag(settings)),
        predictor=_part("readmission model", lambda: _predictor(settings)),
        rows=partial(tenant_rows, settings.POSTGRES_URL),
        knowledge=_part("knowledge graph", lambda: _knowledge(settings)),
        redactor=redactor,
    )


def _part[T](name: str, build: Callable[[], T]) -> T | None:
    try:
        return build()
    except Exception as error:  # whatever is wrong with one part, the gateway starts with the others
        log.warning("%s not ready: %s", name, type(error).__name__)
        return None


# Each part is imported where it is built: one that cannot be imported is not ready either.


def _rag(settings: Settings) -> "TenantRAG":
    from qdrant_client import QdrantClient

    from src.core.embedding import FastEmbedder
    from src.rag.tenant_rag import TenantRAG

    client = QdrantClient(url=settings.QDRANT_URL, timeout=QDRANT_TIMEOUT_S, check_compatibility=False)
    return TenantRAG(client, FastEmbedder())


def _predictor(settings: Settings) -> "Predictor":
    from src.rdl.predict import Predictor

    return Predictor(settings.MODELS_DIR)


def _knowledge(settings: Settings) -> "KnowledgeContext":
    from src.atlaskv.context import KnowledgeContext
    from src.kg.build_triples import load_triples

    return KnowledgeContext(load_triples(settings.TRIPLES_PATH))
