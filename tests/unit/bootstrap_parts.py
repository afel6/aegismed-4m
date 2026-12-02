"""Stand-ins for every part scripts/bootstrap.py calls: no database, no Qdrant, no model and no network."""

from contextlib import contextmanager
from pathlib import Path

import torch
from gateway_client import clean_environment
from qdrant_client import QdrantClient, models
from rdl_cohorts import make_cohort

from src.core.constants import SCHEMA_COLUMNS, TENANT_PREFIX
from src.core.schemas import Document
from src.core.settings import get_settings
from src.core.testing import HashEmbedder
from src.rdl.model import ReadmissionGNN, TrainedModel

SECRET = "s3cret-words"
OWNER_URL = f"postgresql://aegis_owner:{SECRET}@db.test/aegismed"
APP_URL = f"postgresql://aegis_app:{SECRET}@db.test/aegismed"
COLLECTION = "aegismed"
# What the members build; each is a stub until its pull request is merged.
MEMBER_PARTS = (
    "src.data.load_ehr_data.generate_cohort",
    "src.data.load_ehr_data.generate_protocols",
    "src.data.load_ehr_data.load_pubmedqa",
    "src.data.load_ehr_data.pubmedqa_to_documents",
    "src.data.load_ehr_data.seed_database",
    "src.rag.tenant_rag.TenantRAG",
    "src.kg.build_triples.download_hetionet",
    "src.kg.build_triples.build_triples",
)


@contextmanager
def part_environment(monkeypatch, tmp_path):
    """Only these settings, and an empty working folder."""
    with clean_environment(monkeypatch, tmp_path):
        monkeypatch.setenv("POSTGRES_URL", APP_URL)
        monkeypatch.setenv("POSTGRES_OWNER_URL", OWNER_URL)
        yield


class Parts:
    """Installs the stand-ins and records what they were asked for, in `calls`."""

    def __init__(self, monkeypatch, pubmedqa=3):
        self.calls = []
        self.database = {}
        self.embedded = []
        self.client = QdrantClient(":memory:")
        self._pubmedqa = pubmedqa
        parts = self

        class Embedder(HashEmbedder):
            def embed(self, texts):
                parts.embedded.extend(texts)
                return super().embed(texts)

        class RAG:
            def __init__(self, client, embedder):
                self.client, self.embedder = client, embedder

            def index(self, docs):
                parts.calls.append(("index", [doc.doc_id for doc in docs]))
                parts.store(docs, self.embedder)
                return len(docs)

        monkeypatch.setattr("scripts.bootstrap.PUBMEDQA_RECORDS", pubmedqa)
        monkeypatch.setattr("scripts.bootstrap.tenant_rows", self._tenant_rows)
        monkeypatch.setattr("scripts.bootstrap._qdrant", lambda settings: self.client)
        monkeypatch.setattr("src.core.embedding.FastEmbedder", Embedder)
        monkeypatch.setattr("src.rag.tenant_rag.TenantRAG", RAG)
        monkeypatch.setattr("src.rdl.train.train_tenant", self._train_tenant)
        for name in MEMBER_PARTS:
            if name != "src.rag.tenant_rag.TenantRAG":
                monkeypatch.setattr(name, getattr(self, name.rsplit(".", 1)[1]))

    # The database, as the app role reads it and the owner fills it.

    def _tenant_rows(self, url, ctx, table):
        assert url == APP_URL
        return self.database.get(ctx.tenant_id, {}).get(table, [])

    def generate_cohort(self, tenant_id, n_patients, seed):
        self.calls.append(("cohort", tenant_id, n_patients, seed))
        return make_cohort(tenant_id, n_patients=3)

    def seed_database(self, owner_url, cohorts):
        self.calls.append(("seed", owner_url, list(cohorts)))
        self.database.update(cohorts)
        return {table: sum(len(c[table]) for c in cohorts.values()) for table in SCHEMA_COLUMNS}

    # The documents.

    def generate_protocols(self, tenant_id, n_docs=2):
        prefix = TENANT_PREFIX[tenant_id]
        return [_document(f"{prefix}-PROT-{i:02d}", tenant_id) for i in range(1, n_docs + 1)]

    def load_pubmedqa(self, n=1000):
        self.calls.append(("pubmedqa", n))
        return [{"pubid": i} for i in range(self._pubmedqa)]

    def pubmedqa_to_documents(self, records):
        return [_document(f"PMQA-{record['pubid']}", "SHARED") for record in records]

    def store(self, docs, embedder, key="doc_id"):
        if not self.client.collection_exists(COLLECTION):
            size = models.VectorParams(size=embedder.dim, distance=models.Distance.COSINE)
            self.client.create_collection(COLLECTION, vectors_config=size)
        start = self.client.count(COLLECTION).count
        points = [
            models.PointStruct(id=start + i, vector=embedder.embed([doc.text])[0], payload={key: doc.doc_id})
            for i, doc in enumerate(docs)
        ]
        self.client.upsert(COLLECTION, points)

    def stored_ids(self):
        points, _ = self.client.scroll(COLLECTION, limit=100)
        return sorted(point.payload["doc_id"] for point in points)

    # The knowledge graph and the models.

    def write_triples(self):
        path = Path(get_settings().TRIPLES_PATH)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"triples")
        return path

    def download_hetionet(self, dest):
        self.calls.append(("download", dest))
        return dest / "nodes.tsv", dest / "edges.sif.gz"

    def build_triples(self, nodes_tsv, edges_sif, out_path, max_triples=50_000):
        self.calls.append(("build", nodes_tsv, edges_sif, out_path))
        self.write_triples()
        return 7

    def _train_tenant(self, rows, seed):
        tenants = {row["tenant_id"] for table in rows.values() for row in table}
        self.calls.append(("train", tenants, sorted(rows), seed))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            return TrainedModel(min(tenants), seed, ReadmissionGNN())


def _document(doc_id, tenant_id):
    return Document(
        doc_id=doc_id, tenant_id=tenant_id, title=doc_id, text=f"text of {doc_id}", source="synthetic"
    )
