"""Prepare a fresh installation: data, documents, knowledge graph, embedder and readmission models.

    python -m scripts.bootstrap [--only STEP ...] [--skip STEP ...]

The steps, always in this order:

1. seed      both clinics' synthetic records go into the database.
2. index     the clinics' protocols and the shared PubMedQA corpus go into Qdrant.
3. triples   the knowledge-graph file is built when it is missing.
4. embedder  the embedding model is downloaded, so that the service never has to.
5. train     each clinic gets its readmission model, trained on its own rows.

What is already there is left as it is, so a second run is safe. Each task prints that it starts and what it
did. A part that is not finished yet is "not ready"; a failure is one line on stderr, the run goes on and the
exit code is 1.
"""

import argparse
import sys
import traceback
from collections.abc import Callable
from contextlib import redirect_stderr
from functools import partial
from io import StringIO
from pathlib import Path, PurePath
from time import monotonic, sleep
from typing import TYPE_CHECKING, Any, NamedTuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # run as a file, only scripts/ is on the import path
    sys.path.insert(0, str(ROOT))

from pydantic import Field  # noqa: E402

from src.core.constants import SCHEMA_COLUMNS, TENANTS  # noqa: E402
from src.core.rows import tenant_rows  # noqa: E402
from src.core.schemas import Document, TenantContext, TenantID  # noqa: E402
from src.core.settings import Settings, settings_or_exit  # noqa: E402

if TYPE_CHECKING:
    from qdrant_client import QdrantClient

COHORT_PATIENTS = 400
SEED = 42
PUBMEDQA_RECORDS = 1000
PUBMEDQA_PREFIX = "PMQA-"
COLLECTION = "aegismed"  # the default collection of TenantRAG
PAGE = 1000
QDRANT_TIMEOUT_S = 60
# A Qdrant that was started a moment ago is waited for this long.
QDRANT_WAIT_S = 30
QDRANT_RETRY_S = 1

ALREADY_THERE = "already there"


class NotReady(Exception):
    """The step needs something that does not exist yet; its text is the friendly reason."""


class StepFailed(Exception):
    """The step cannot be done; its text is the friendly reason."""


class Task(NamedTuple):
    """One thing a step does: `run` returns its result line, `hint` says what to check when it fails."""

    label: str
    run: Callable[[Settings], str]
    hint: str


class OwnerSettings(Settings):
    """The settings and the url of the role that owns the tables, which only seeding needs."""

    POSTGRES_OWNER_URL: str = Field(default="", repr=False)


# Members' parts and slow libraries are imported where they are used: one that is missing stops its step only.


def seed(settings: Settings) -> str:
    """Adds the demo cohort of each clinic that has no rows."""
    from src.data.load_ehr_data import generate_cohort, seed_database

    missing = [tenant for tenant in TENANTS if not _is_seeded(settings, tenant)]
    if not missing:
        return f"{ALREADY_THERE} for {', '.join(TENANTS)}"
    cohorts = {tenant: generate_cohort(tenant, COHORT_PATIENTS, SEED) for tenant in missing}
    owner_url = OwnerSettings().POSTGRES_OWNER_URL
    if not owner_url:
        raise StepFailed("POSTGRES_OWNER_URL is not set")
    added = seed_database(owner_url, cohorts)
    return f"{sum(added.values())} rows added for {', '.join(missing)}"


def index_protocols(settings: Settings) -> str:
    """Stores the protocols of both clinics that the index does not hold."""
    from src.data.load_ehr_data import generate_protocols

    docs = [doc for tenant in TENANTS for doc in generate_protocols(tenant)]
    client = _qdrant(settings)
    return _index(client, docs, _indexed_ids(client))


def index_pubmedqa(settings: Settings) -> str:
    """Stores the PubMedQA documents that the index does not hold; nothing is downloaded when it holds all."""
    from src.data.load_ehr_data import load_pubmedqa, pubmedqa_to_documents

    client = _qdrant(settings)
    known = _indexed_ids(client)
    if sum(doc_id.startswith(PUBMEDQA_PREFIX) for doc_id in known) >= PUBMEDQA_RECORDS:
        return ALREADY_THERE
    return _index(client, pubmedqa_to_documents(load_pubmedqa(PUBMEDQA_RECORDS)), known)


def build_knowledge(settings: Settings) -> str:
    """Builds the triples file from the downloaded graph, unless it is there."""
    from src.kg.build_triples import build_triples, download_hetionet

    path = settings.TRIPLES_PATH
    if path.is_file():
        return ALREADY_THERE
    nodes, edges = download_hetionet(path.parent / "raw" / "hetionet")
    return f"{build_triples(nodes, edges, path)} triples built"


def warm_up(settings: Settings) -> str:
    """Loads the embedding model, which downloads it on the first run."""
    from src.core.embedding import FastEmbedder

    FastEmbedder().embed(["warm-up"])
    return "ready"


def train(tenant: TenantID, settings: Settings) -> str:
    """Trains the clinic's readmission model on its rows, unless its file is there."""
    from src.rdl.model import load_model, save_model
    from src.rdl.train import train_tenant

    try:
        load_model(settings.MODELS_DIR, tenant)
    except FileNotFoundError:
        pass
    else:
        return ALREADY_THERE
    rows = _clinic_rows(settings, tenant)
    if not all(rows.values()):  # a model of a half-seeded clinic would be kept by every later run
        raise NotReady("the database does not hold all of this clinic's rows yet")
    save_model(train_tenant(rows, SEED), settings.MODELS_DIR)
    return "model trained"


_DATABASE_HINT = (
    "check that Postgres runs and that the passwords in .env are the ones it was first started with"
)
_INDEX_HINT = "check that Qdrant runs and that this machine is online for the first run"
_ONLINE_HINT = "check that this machine is online for the first run and that the disk is not full"
_TRAIN_HINT = (
    "check that Postgres runs; a model file that cannot be used must be deleted from the models folder"
)

STEPS: dict[str, tuple[Task, ...]] = {
    "seed": (Task("seed", seed, _DATABASE_HINT),),
    "index": (
        Task("index protocols", index_protocols, _INDEX_HINT),
        Task("index PubMedQA", index_pubmedqa, _INDEX_HINT),
    ),
    "triples": (Task("triples", build_knowledge, _ONLINE_HINT),),
    "embedder": (Task("embedder", warm_up, _ONLINE_HINT),),
    "train": tuple(Task(f"train {tenant}", partial(train, tenant), _TRAIN_HINT) for tenant in TENANTS),
}


def run_task(task: Task, settings: Settings) -> bool:
    """Runs the task and prints its line; False when it failed."""
    print(f"{task.label}: started", flush=True)
    try:
        # What a library logs can hold urls; the line below says all there is to say.
        with redirect_stderr(StringIO()):
            result = task.run(settings)
    except NotImplementedError as error:
        result = f"not ready, {_file_of(error)} is not finished yet"
    except NotReady as error:
        result = f"not ready, {error}"
    except StepFailed as error:
        return _failed(task, f"failed, {error}")
    except (Exception, SystemExit) as error:  # a part may also end the program; its text can hold a url
        return _failed(task, f"failed ({type(error).__name__}), {task.hint}")
    print(f"{task.label}: {result}", flush=True)
    return True


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    settings = settings_or_exit()
    chosen = [name for name in STEPS if (not args.only or name in args.only) and name not in args.skip]
    results = [run_task(task, settings) for name in chosen for task in STEPS[name]]
    return 0 if all(results) else 1


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bootstrap", description=__doc__.splitlines()[0])
    options = {"nargs": "+", "action": "extend", "default": [], "choices": list(STEPS), "metavar": "STEP"}
    parser.add_argument("--only", help=f"run only these steps: {', '.join(STEPS)}", **options)
    parser.add_argument("--skip", help="run all but these steps", **options)
    return parser


def _failed(task: Task, line: str) -> bool:
    print(f"{task.label}: {line}", file=sys.stderr, flush=True)
    return False


def _file_of(error: Exception) -> str:
    return PurePath(traceback.extract_tb(error.__traceback__)[-1].filename).name


def _clinic_rows(settings: Settings, tenant: TenantID) -> dict[str, list[dict[str, Any]]]:
    ctx = TenantContext(tenant_id=tenant, trace_id="bootstrap", mode=settings.MODE)
    return {table: tenant_rows(settings.POSTGRES_URL, ctx, table) for table in SCHEMA_COLUMNS}


def _is_seeded(settings: Settings, tenant: TenantID) -> bool:
    filled = [bool(rows) for rows in _clinic_rows(settings, tenant).values()]
    if any(filled) and not all(filled):
        raise StepFailed(f"{tenant} is only partly seeded: empty its tables and run this again")
    return all(filled)


def _qdrant(settings: Settings) -> "QdrantClient":
    """A client of the Qdrant server, once it answers."""
    from qdrant_client import QdrantClient
    from qdrant_client.http.exceptions import ResponseHandlingException

    client = QdrantClient(url=settings.QDRANT_URL, timeout=QDRANT_TIMEOUT_S, check_compatibility=False)
    deadline = monotonic() + QDRANT_WAIT_S
    while True:
        try:
            client.get_collections()
            return client
        except ResponseHandlingException:
            if monotonic() >= deadline:
                raise
            sleep(QDRANT_RETRY_S)


def _indexed_ids(client: "QdrantClient") -> set[str]:
    """The doc_ids of the documents in the index."""
    known: set[str] = set()
    if not client.collection_exists(COLLECTION):
        return known
    offset = None
    while True:
        points, offset = client.scroll(COLLECTION, limit=PAGE, offset=offset, with_payload=["doc_id"])
        ids = {(point.payload or {}).get("doc_id") for point in points}
        if None in ids:
            raise StepFailed("the index holds points without a doc_id, so nothing was added to it")
        known |= ids
        if offset is None:
            return known


def _index(client: "QdrantClient", docs: list[Document], known: set[str]) -> str:
    from src.core.embedding import FastEmbedder
    from src.rag.tenant_rag import TenantRAG

    rag = TenantRAG(client, FastEmbedder())
    missing = [doc for doc in docs if doc.doc_id not in known]
    if not missing:
        return ALREADY_THERE
    return f"{rag.index(missing)} documents added"


if __name__ == "__main__":
    sys.exit(main())
