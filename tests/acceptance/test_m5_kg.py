"""Acceptance tests for M5: Hetionet edges turned into knowledge-graph triples and saved as parquet.

The task card is docs/tasks/M5.md. Every test is a strict xfail while tests/acceptance/pending/M5 exists.
"""

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.core.schemas import Triple
from src.kg.build_triples import TRIPLE_COLUMNS, build_triples, load_triples, parse_hetionet

pytestmark = pytest.mark.member("M5")

# A hand-written sample in the Hetionet v1.0 file format (tab-separated, header line, CRLF line ends).
FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "hetionet"
NODES_TSV = FIXTURES / "nodes.tsv"
EDGES_SIF = FIXTURES / "edges.sif"
COLUMNS = ["subject", "predicate", "object", "tenant_scope", "source"]
SOURCE = "hetionet-v1.0"


def _shared(subject, predicate, obj):
    return Triple(subject=subject, predicate=predicate, object=obj, tenant_scope="SHARED", source=SOURCE)


# Every triple the sample gives with DEFAULT_METAEDGES, once each. Near its top, edges.sif also holds one edge
# listed twice, two Ibuprofen edges whose targets (Side Effect::C0015672, Symptom::D005221) are both named
# "Fatigue", and two edges of metaedges outside the mapping (DlA, Gr>G).
EXPECTED = {
    _shared("Metformin", "treats", "type 2 diabetes mellitus"),
    _shared("Ibuprofen", "causes_side_effect", "Fatigue"),
    _shared("Ibuprofen", "palliates", "rheumatoid arthritis"),
    _shared("Acetylsalicylic acid", "palliates", "rheumatoid arthritis"),
    _shared("type 2 diabetes mellitus", "associates_gene", "IRS1"),
    _shared("Alzheimer's disease", "associates_gene", "APOE"),
    _shared("type 1 diabetes mellitus", "associates_gene", "INS"),
    _shared("type 2 diabetes mellitus", "presents_symptom", "Fatigue"),
    _shared("type 1 diabetes mellitus", "presents_symptom", "Abdomen, Acute"),
    _shared("Metformin", "causes_side_effect", "Lactic acidosis"),
    _shared("Acetylsalicylic acid", "causes_side_effect", "Gastrointestinal haemorrhage"),
    _shared("type 2 diabetes mellitus", "resembles", "type 1 diabetes mellitus"),
}


def _row(*values):
    return dict(zip(COLUMNS, values, strict=True))


def _rows(path):
    """The rows of a parquet file as dicts, read with pyarrow rather than load_triples."""
    return pq.read_table(path).to_pylist()


def test_parse_maps_ids_to_names_and_predicates():
    triples = parse_hetionet(NODES_TSV, EDGES_SIF)

    assert all(isinstance(triple, Triple) for triple in triples)
    assert set(triples) == EXPECTED


def test_unknown_metaedge_skipped():
    triples = parse_hetionet(NODES_TSV, EDGES_SIF)
    assert "islet of Langerhans" not in {triple.object for triple in triples}  # reached only by the DlA edge
    assert "INS" not in {triple.subject for triple in triples}  # source only of the Gr>G edge

    # A mapping given by the caller replaces the default one: only its metaedges, with its predicates.
    custom = parse_hetionet(NODES_TSV, EDGES_SIF, {"DlA": "localizes", "Gr>G": "regulates"})
    assert set(custom) == {
        _shared("type 1 diabetes mellitus", "localizes", "islet of Langerhans"),
        _shared("INS", "regulates", "IRS1"),
    }
    assert len(custom) == 2
    assert parse_hetionet(NODES_TSV, EDGES_SIF, {}) == []


def test_duplicates_removed():
    triples = parse_hetionet(NODES_TSV, EDGES_SIF)

    assert len(triples) == len(set(triples)) == len(EXPECTED)
    assert triples.count(_shared("Metformin", "treats", "type 2 diabetes mellitus")) == 1  # edge listed twice
    assert triples.count(_shared("Ibuprofen", "causes_side_effect", "Fatigue")) == 1  # two ids, one name


def test_parquet_columns_exact(tmp_path):
    out = tmp_path / "med_triples.parquet"
    written = build_triples(NODES_TSV, EDGES_SIF, out)

    assert TRIPLE_COLUMNS == COLUMNS
    assert pq.read_schema(out).names == COLUMNS
    assert written == pq.read_metadata(out).num_rows == len(EXPECTED)


def test_max_triples_respected(tmp_path):
    for cap in (1, len(EXPECTED) - 1, len(EXPECTED), len(EXPECTED) + 1):
        out = tmp_path / f"max_{cap}.parquet"
        written = build_triples(NODES_TSV, EDGES_SIF, out, max_triples=cap)
        rows = [Triple(**row) for row in _rows(out)]

        assert written == len(rows) == min(cap, len(EXPECTED)), f"max_triples={cap}"
        assert len(set(rows)) == len(rows), f"max_triples={cap}"
        assert set(rows) <= EXPECTED, f"max_triples={cap}"


def test_all_scope_shared_source_hetionet(tmp_path):
    custom = parse_hetionet(NODES_TSV, EDGES_SIF, {"DlA": "localizes"})
    triples = parse_hetionet(NODES_TSV, EDGES_SIF) + custom
    out = tmp_path / "med_triples.parquet"
    build_triples(NODES_TSV, EDGES_SIF, out)
    table = pq.read_table(out)

    assert {(triple.tenant_scope, triple.source) for triple in triples} == {("SHARED", SOURCE)}
    assert set(table.column("tenant_scope").to_pylist()) == {"SHARED"}
    assert set(table.column("source").to_pylist()) == {SOURCE}


def test_load_roundtrip(tmp_path):
    out = tmp_path / "med_triples.parquet"
    build_triples(NODES_TSV, EDGES_SIF, out)
    loaded = load_triples(out)

    assert loaded == [Triple(**row) for row in _rows(out)]
    assert set(loaded) == EXPECTED

    # A file another tool wrote comes back row for row, in file order, with a repeated row and a clinic's row.
    shared_row = _row("type 2 diabetes mellitus", "treated_by", "Metformin", "SHARED", SOURCE)
    clinic_row = _row("A-0007", "has_readmission_risk", "High", "Clinic_A", "rdl")
    stored = [shared_row, clinic_row, shared_row]
    other = tmp_path / "other.parquet"
    pq.write_table(pa.Table.from_pylist(stored), other)

    assert load_triples(other) == [Triple(**row) for row in stored]
