"""Each step of scripts/bootstrap.py over stand-ins: a first run, a second run, and what stops it."""

from pathlib import Path

import pytest
from bootstrap_parts import OWNER_URL, Parts, part_environment
from qdrant_client.http.exceptions import ResponseHandlingException
from rdl_cohorts import make_cohort

from scripts import bootstrap
from scripts.bootstrap import main
from src.core.constants import SCHEMA_COLUMNS, TENANTS
from src.core.settings import get_settings
from src.core.testing import HashEmbedder
from src.rdl.model import load_model, model_path

PROTOCOLS = ["A-PROT-01", "A-PROT-02", "B-PROT-01", "B-PROT-02"]
PUBMEDQA = ["PMQA-0", "PMQA-1", "PMQA-2"]


@pytest.fixture(autouse=True)
def environment(monkeypatch, tmp_path):
    with part_environment(monkeypatch, tmp_path):
        yield


@pytest.fixture
def parts(monkeypatch):
    return Parts(monkeypatch)


def _run(capsys, *steps):
    """The exit code and the result of each task, by its label."""
    code = main(["--only", *steps])
    out, err = capsys.readouterr()
    lines = [line for line in (out + err).splitlines() if not line.endswith(": started")]
    return code, dict(line.split(": ", 1) for line in lines)


def _calls(parts, name):
    return [call for call in parts.calls if call[0] == name]


# seed


def test_seed_fills_both_clinics_with_the_demo_cohort_in_one_call(parts, capsys):
    code, results = _run(capsys, "seed")
    assert code == 0
    assert _calls(parts, "cohort") == [("cohort", tenant, 400, 42) for tenant in TENANTS]
    assert _calls(parts, "seed") == [("seed", OWNER_URL, list(TENANTS))]
    rows = sum(len(table) for cohort in parts.database.values() for table in cohort.values())
    assert results["seed"] == f"{rows} rows added for Clinic_A, Clinic_B"


def test_a_second_seed_adds_nothing_and_says_so(parts, capsys):
    _run(capsys, "seed")
    parts.calls.clear()
    code, results = _run(capsys, "seed")
    assert (code, results["seed"]) == (0, "already there for Clinic_A, Clinic_B")
    assert parts.calls == []


def test_only_the_clinic_that_is_missing_is_seeded(parts, capsys):
    parts.database["Clinic_A"] = make_cohort("Clinic_A", n_patients=2)
    assert _run(capsys, "seed")[0] == 0
    assert _calls(parts, "seed") == [("seed", OWNER_URL, ["Clinic_B"])]


@pytest.mark.parametrize("table", SCHEMA_COLUMNS)
def test_a_half_seeded_clinic_is_left_as_it_is_and_named(parts, capsys, table):
    parts.database["Clinic_B"] = {**make_cohort("Clinic_B", n_patients=2), table: []}
    code, results = _run(capsys, "seed")
    assert code == 1 and results["seed"].startswith("failed, Clinic_B is only partly seeded")
    assert parts.calls == []


def test_seed_needs_the_owner_url(parts, capsys, monkeypatch):
    monkeypatch.delenv("POSTGRES_OWNER_URL")
    code, results = _run(capsys, "seed")
    assert (code, results["seed"]) == (1, "failed, POSTGRES_OWNER_URL is not set")


def test_the_owner_url_is_read_from_the_env_file_too(parts, capsys, monkeypatch):
    monkeypatch.delenv("POSTGRES_OWNER_URL")
    Path(".env").write_text(f"POSTGRES_OWNER_URL={OWNER_URL}\n", encoding="utf-8")
    assert _run(capsys, "seed")[0] == 0
    assert _calls(parts, "seed")[0][1] == OWNER_URL


# index


def test_index_stores_the_protocols_and_then_the_shared_corpus(parts, capsys):
    code, results = _run(capsys, "index")
    assert code == 0
    assert _calls(parts, "index") == [("index", PROTOCOLS), ("index", PUBMEDQA)]
    assert results == {"index protocols": "4 documents added", "index PubMedQA": "3 documents added"}


def test_a_second_index_adds_and_downloads_nothing_and_says_so(parts, capsys):
    _run(capsys, "index")
    parts.calls.clear()
    code, results = _run(capsys, "index")
    assert code == 0 and parts.calls == []
    assert results == {"index protocols": "already there", "index PubMedQA": "already there"}
    assert parts.stored_ids() == sorted(PROTOCOLS + PUBMEDQA)


def test_an_unfinished_index_is_completed(parts, capsys):
    parts.store(
        [*parts.generate_protocols("Clinic_B"), *parts.pubmedqa_to_documents([{"pubid": 1}])], HashEmbedder()
    )
    _run(capsys, "index")
    assert _calls(parts, "index") == [("index", PROTOCOLS[:2]), ("index", ["PMQA-0", "PMQA-2"])]
    assert parts.stored_ids() == sorted(PROTOCOLS + PUBMEDQA)


def test_an_index_of_several_pages_is_read_whole(parts, capsys, monkeypatch):
    monkeypatch.setattr(bootstrap, "PAGE", 2)
    _run(capsys, "index")
    parts.calls.clear()
    assert _run(capsys, "index")[0] == 0
    assert parts.calls == []


def test_a_failed_download_keeps_the_protocols(parts, capsys, monkeypatch):
    def offline(n):
        raise ConnectionError("hub")

    monkeypatch.setattr("src.data.load_ehr_data.load_pubmedqa", offline)
    code, results = _run(capsys, "index")
    assert code == 1 and results["index PubMedQA"].startswith("failed (ConnectionError), ")
    assert parts.stored_ids() == PROTOCOLS


def test_an_index_without_document_ids_is_left_as_it_is(parts, capsys):
    parts.store(parts.generate_protocols("Clinic_A"), HashEmbedder(), key="other")
    code, results = _run(capsys, "index")
    assert code == 1 and _calls(parts, "index") == []
    assert results["index protocols"].startswith("failed, the index holds points without a doc_id")


class FlakyServer:
    """A Qdrant that refuses the first `refusals` calls; `made` holds the arguments of its client."""

    def __init__(self, monkeypatch, refusals):
        self.refusals, self.asked, self.made, self.now = refusals, 0, [], 0.0
        monkeypatch.setattr("qdrant_client.QdrantClient", self._client)
        monkeypatch.setattr(bootstrap, "monotonic", lambda: self.now)
        monkeypatch.setattr(bootstrap, "sleep", self._sleep)

    def _client(self, **kwargs):
        self.made.append(kwargs)
        return self

    def _sleep(self, seconds):
        self.now += seconds

    def get_collections(self):
        self.asked += 1
        if self.asked <= self.refusals:
            raise ResponseHandlingException(ConnectionError("refused"))


def test_a_qdrant_that_is_still_starting_is_waited_for(monkeypatch):
    server = FlakyServer(monkeypatch, refusals=3)
    assert bootstrap._qdrant(get_settings()) is server
    assert server.asked == 4 and server.made[0]["url"] == "http://127.0.0.1:6333"


def test_the_wait_for_qdrant_ends(monkeypatch):
    server = FlakyServer(monkeypatch, refusals=10_000)
    with pytest.raises(ResponseHandlingException):
        bootstrap._qdrant(get_settings())
    assert server.now == bootstrap.QDRANT_WAIT_S


# triples


def test_triples_are_built_when_the_file_is_missing(parts, capsys):
    code, results = _run(capsys, "triples")
    path = get_settings().TRIPLES_PATH
    raw = path.parent / "raw" / "hetionet"
    assert (code, results["triples"]) == (0, "7 triples built")
    assert parts.calls == [("download", raw), ("build", raw / "nodes.tsv", raw / "edges.sif.gz", path)]


def test_a_triples_file_that_is_there_is_reused(parts, capsys):
    path = parts.write_triples()
    code, results = _run(capsys, "triples")
    assert (code, results["triples"], parts.calls) == (0, "already there", [])
    assert path.read_bytes() == b"triples"


# embedder


def test_the_warm_up_embeds_a_text(parts, capsys):
    code, results = _run(capsys, "embedder")
    assert (code, results["embedder"]) == (0, "ready")
    assert len(parts.embedded) == 1 and parts.embedded[0].strip()


# train


def test_each_clinic_gets_a_model_from_its_own_rows(parts, capsys):
    parts.database.update({tenant: make_cohort(tenant, n_patients=3) for tenant in TENANTS})
    code, results = _run(capsys, "train")
    assert code == 0
    assert results == {f"train {tenant}": "model trained" for tenant in TENANTS}
    assert parts.calls == [("train", {tenant}, sorted(SCHEMA_COLUMNS), 42) for tenant in TENANTS]
    for tenant in TENANTS:
        assert load_model(get_settings().MODELS_DIR, tenant).seed == 42


def test_trained_models_are_reused(parts, capsys):
    parts.database.update({tenant: make_cohort(tenant, n_patients=3) for tenant in TENANTS})
    _run(capsys, "train")
    parts.calls.clear()
    code, results = _run(capsys, "train")
    assert code == 0 and parts.calls == []
    assert results == {f"train {tenant}": "already there" for tenant in TENANTS}


def test_a_clinic_without_rows_is_not_ready_and_the_other_is_trained(parts, capsys):
    parts.database["Clinic_B"] = make_cohort("Clinic_B", n_patients=3)
    code, results = _run(capsys, "train")
    assert code == 0
    assert results == {
        "train Clinic_A": "not ready, the database does not hold all of this clinic's rows yet",
        "train Clinic_B": "model trained",
    }


@pytest.mark.parametrize("table", SCHEMA_COLUMNS)
def test_a_half_seeded_clinic_gets_no_model_until_it_is_seeded_whole(parts, capsys, table):
    half = {**make_cohort("Clinic_B", n_patients=2), table: []}
    parts.database.update({"Clinic_A": make_cohort("Clinic_A", n_patients=3), "Clinic_B": half})
    code, results = _run(capsys, "seed", "train")
    assert code == 1 and results["seed"].startswith("failed, Clinic_B is only partly seeded")
    assert results["train Clinic_A"] == "model trained"
    assert results["train Clinic_B"] == "not ready, the database does not hold all of this clinic's rows yet"
    assert not model_path(get_settings().MODELS_DIR, "Clinic_B").exists()

    parts.database["Clinic_B"] = {}
    code, results = _run(capsys, "seed", "train")
    assert code == 0 and results["seed"].endswith("rows added for Clinic_B")
    assert results["train Clinic_B"] == "model trained"
    assert load_model(get_settings().MODELS_DIR, "Clinic_B").seed == 42


def test_a_damaged_model_is_named_and_not_replaced(parts, capsys):
    parts.database.update({tenant: make_cohort(tenant, n_patients=3) for tenant in TENANTS})
    path = model_path(get_settings().MODELS_DIR, "Clinic_A")
    path.parent.mkdir(parents=True)
    path.write_bytes(b"damaged")
    code, results = _run(capsys, "train")
    assert code == 1 and results["train Clinic_A"].startswith("failed (ModelFileError), ")
    assert results["train Clinic_B"] == "model trained"
    assert path.read_bytes() == b"damaged"


def test_a_second_full_run_changes_nothing(parts, capsys):
    steps = list(bootstrap.STEPS)
    assert _run(capsys, *steps)[0] == 0
    parts.calls.clear()
    code, results = _run(capsys, *steps)
    assert code == 0 and parts.calls == []
    assert {name for name, line in results.items() if line.startswith("already there")} == set(results) - {
        "embedder"
    }
