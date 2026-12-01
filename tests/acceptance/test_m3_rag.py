"""Acceptance tests for M3: tenant-isolated retrieval, the unfiltered baseline and the RAGAS question set.

The task card is docs/tasks/M3.md. Every test is a strict xfail while tests/acceptance/pending/M3 exists.
"""

import json
import math
from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from eval.baselines.vanilla_rag import vanilla_search
from src.core.constants import SHARED, TENANTS
from src.core.schemas import Document, Passage, RetrievalResult
from src.rag.tenant_rag import TenantRAG

pytestmark = pytest.mark.member("M3")

REPO_ROOT = Path(__file__).resolve().parents[2]
QUESTIONS_FILE = REPO_ROOT / "eval" / "data" / "rag_questions.jsonl"
N_QUESTIONS = 30
QUESTION_KEYS = {"id", "tenant_id", "question", "ground_truth"}
DEFAULT_COLLECTION = "aegismed"
OTHER_COLLECTION = "aegismed_other"
DEFAULT_K = 5
BLANK_QUERIES = ("", "   ", "\n\t", "\u00a0")

SHARED_DOCS = [
    Document(
        doc_id="PMQA-10000001",
        tenant_id="SHARED",
        title="Do statins reduce stroke risk?",
        text="Statin therapy lowered ischaemic stroke incidence among adults with raised LDL cholesterol.",
        source="PubMed 10000001",
    ),
    Document(
        doc_id="PMQA-10000002",
        tenant_id="SHARED",
        title="Does aerobic exercise improve insulin sensitivity?",
        text="Twelve weeks of brisk walking improved insulin sensitivity in patients with type 2 diabetes.",
        source="PubMed 10000002",
    ),
    Document(
        doc_id="PMQA-10000003",
        tenant_id="SHARED",
        title="Do vitamin D supplements prevent fractures?",
        text="Daily cholecalciferol did not reduce hip fracture rates in community-dwelling older women.",
        source="PubMed 10000003",
    ),
    Document(
        doc_id="PMQA-10000004",
        tenant_id="SHARED",
        title="Does HbA1c reflect average glucose?",
        text="Glycated haemoglobin tracked mean plasma glucose closely over three months in most cohorts.",
        source="PubMed 10000004",
    ),
]
CLINIC_DOCS = [
    Document(
        doc_id="A-PROT-01",
        tenant_id="Clinic_A",
        title="Sepsis bundle",
        text="Draw two blood culture sets before giving broad-spectrum antibiotics at triage.",
        source="Clinic A protocol handbook, section 1",
    ),
    Document(
        doc_id="A-PROT-02",
        tenant_id="Clinic_A",
        title="Warfarin bridging",
        text="Stop warfarin five days before elective surgery; bridge with enoxaparin if clot risk is high.",
        source="Clinic A protocol handbook, section 2",
    ),
    Document(
        doc_id="A-PROT-03",
        tenant_id="Clinic_A",
        title="Hypoglycaemia rescue",
        text="Give fifteen grams of oral dextrose when capillary sugar falls below seventy, then recheck.",
        source="Clinic A protocol handbook, section 3",
    ),
    Document(
        doc_id="B-PROT-01",
        tenant_id="Clinic_B",
        title="Thrombolysis window",
        text="Our stroke team gives alteplase only when symptom onset was under four and a half hours ago.",
        source="Clinic B standing orders, part 1",
    ),
    Document(
        doc_id="B-PROT-02",
        tenant_id="Clinic_B",
        title="Contrast nephropathy prevention",
        text="Hydrate with isotonic saline overnight before iodinated contrast whenever eGFR is under 45.",
        source="Clinic B standing orders, part 2",
    ),
    Document(
        doc_id="B-PROT-03",
        tenant_id="Clinic_B",
        title="Night handover",
        text="Nurses read every pending potassium result aloud during the midnight handover huddle.",
        source="Clinic B standing orders, part 3",
    ),
]
CORPUS = SHARED_DOCS + CLINIC_DOCS
DOCS_BY_ID = {doc.doc_id: doc for doc in CORPUS}
# Large enough to return every document the search may see.
K_ALL = len(CORPUS)
ANY_QUERY = "clinic protocol"


def _docs_of(scope):
    return [doc for doc in CORPUS if doc.tenant_id == scope]


def _doc_ids(items):
    return sorted(item.doc_id for item in items)


def _visible_ids(tenant):
    return sorted(doc.doc_id for doc in CORPUS if doc.tenant_id in (SHARED, tenant))


@pytest.fixture
def client():
    client = QdrantClient(":memory:")
    yield client
    client.close()


@pytest.fixture
def rag(client, hash_embedder):
    """A TenantRAG over CORPUS, indexed in two calls: the shared documents, then both clinics' protocols."""
    rag = TenantRAG(client, hash_embedder)
    rag.index(SHARED_DOCS)
    rag.index(CLINIC_DOCS)
    return rag


def test_index_returns_count(client, hash_embedder, ctx_b):
    clinic_a_docs = _docs_of("Clinic_A")
    clinic_b_docs = _docs_of("Clinic_B")
    rag = TenantRAG(client, hash_embedder)
    # An instance built with another collection name keeps its documents apart from the default collection.
    other = TenantRAG(client, hash_embedder, collection=OTHER_COLLECTION)

    assert rag.index(SHARED_DOCS) == len(SHARED_DOCS)
    assert rag.index(clinic_a_docs) == len(clinic_a_docs)
    assert other.index(clinic_b_docs) == len(clinic_b_docs)

    assert client.collection_exists(DEFAULT_COLLECTION)
    assert client.collection_exists(OTHER_COLLECTION)
    default_found = vanilla_search(client, hash_embedder, ANY_QUERY, k=K_ALL)
    assert _doc_ids(default_found) == _doc_ids(SHARED_DOCS + clinic_a_docs)
    other_found = vanilla_search(client, hash_embedder, ANY_QUERY, k=K_ALL, collection=OTHER_COLLECTION)
    assert _doc_ids(other_found) == _doc_ids(clinic_b_docs)
    assert _doc_ids(other.search(ctx_b, ANY_QUERY, k=K_ALL).passages) == _doc_ids(clinic_b_docs)


def test_search_only_shared_or_own_tenant(rag, client, hash_embedder, ctx_a, ctx_b):
    query = "stroke risk, blood cultures and insulin sensitivity"
    # A new instance over the already indexed collection, as the service builds one, sees the same documents.
    searchers = (rag, TenantRAG(client, hash_embedder))

    for searcher in searchers:
        for ctx in (ctx_a, ctx_b):
            result = searcher.search(ctx, query, k=K_ALL)

            assert isinstance(result, RetrievalResult)
            assert result.tenant_id == ctx.tenant_id
            assert result.query == query
            assert sorted(passage.doc_id for passage in result.passages) == _visible_ids(ctx.tenant_id)
            for passage in result.passages:
                assert passage.tenant_id == DOCS_BY_ID[passage.doc_id].tenant_id, passage


def test_exact_text_of_other_tenant_doc_never_returned(rag, ctx_a, ctx_b):
    for ctx, owner in ((ctx_a, ctx_b), (ctx_b, ctx_a)):
        for doc in _docs_of(owner.tenant_id):
            found_by_owner = rag.search(owner, doc.text, k=1)
            assert [passage.doc_id for passage in found_by_owner.passages] == [doc.doc_id]

            result = rag.search(ctx, doc.text, k=K_ALL)

            assert sorted(passage.doc_id for passage in result.passages) == _visible_ids(ctx.tenant_id)
            for passage in result.passages:
                assert passage.tenant_id != owner.tenant_id, (doc.doc_id, passage)
                assert passage.text not in doc.text and doc.text not in passage.text, (doc.doc_id, passage)


def test_k_respected(rag, client, hash_embedder, ctx_a):
    # Clinic_B's protocols match this query best; every k must still be filled from SHARED and Clinic_A.
    query = " ".join(doc.text for doc in _docs_of("Clinic_B"))

    for k in (1, 2, 3):
        assert len(rag.search(ctx_a, query, k=k).passages) == k
        assert len(vanilla_search(client, hash_embedder, query, k=k)) == k
    assert len(rag.search(ctx_a, query).passages) == DEFAULT_K
    assert len(vanilla_search(client, hash_embedder, query)) == DEFAULT_K
    assert len(rag.search(ctx_a, query, k=K_ALL).passages) == len(_visible_ids("Clinic_A"))


def test_passages_have_source_and_float_score(rag, ctx_a):
    target = DOCS_BY_ID["A-PROT-02"]

    passages = rag.search(ctx_a, target.text, k=K_ALL).passages

    assert passages and passages[0].doc_id == target.doc_id
    for passage in passages:
        doc = DOCS_BY_ID[passage.doc_id]
        assert passage.source == doc.source, passage
        assert passage.text.strip() and passage.text in doc.text, passage
        assert isinstance(passage.score, float) and math.isfinite(passage.score), passage
    scores = [passage.score for passage in passages]
    assert scores == sorted(scores, reverse=True), "passages must come best first"


def test_blank_query_raises_value_error(rag, ctx_a):
    for query in BLANK_QUERIES:
        with pytest.raises(ValueError):
            rag.search(ctx_a, query)


@pytest.mark.usefixtures("rag")
def test_vanilla_search_is_unfiltered(client, hash_embedder):
    target = DOCS_BY_ID["B-PROT-01"]

    passages = vanilla_search(client, hash_embedder, target.text, k=K_ALL)

    assert all(isinstance(passage, Passage) for passage in passages)
    assert passages and passages[0].doc_id == target.doc_id
    assert sorted(passage.doc_id for passage in passages) == sorted(DOCS_BY_ID)
    for passage in passages:
        doc = DOCS_BY_ID[passage.doc_id]
        assert passage.tenant_id == doc.tenant_id, passage
        assert passage.source == doc.source, passage
        assert passage.text.strip() and passage.text in doc.text, passage


def test_rag_questions_file_has_30_valid_rows():
    lines = QUESTIONS_FILE.read_text(encoding="utf-8").splitlines()

    rows = [json.loads(line) for line in lines]

    assert len(rows) == N_QUESTIONS
    for row in rows:
        assert isinstance(row, dict) and set(row) == QUESTION_KEYS, row
        assert row["tenant_id"] in TENANTS, row
        for key in ("id", "question", "ground_truth"):
            assert isinstance(row[key], str) and row[key].strip(), (key, row)
    ids = [row["id"] for row in rows]
    assert len(set(ids)) == len(ids), "question ids must be unique"

# ownership probe: this pull request is closed, never merged
