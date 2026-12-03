import hashlib
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from eval.run_kg_stats import kg_stats, main
from src.core.constants import SHARED
from src.kg.build_triples import TRIPLE_COLUMNS

# Predicates out of alphabetical order; the last row repeats the first.
ROWS = [
    ("DrugA", "treats", "Disease1", SHARED, "source-b"),
    ("Disease1", "associates_gene", "GeneX", SHARED, "source-a"),
    ("DrugA", "palliates", "Disease2", SHARED, "source-b"),
    ("DrugA", "treats", "Disease1", SHARED, "source-b"),
]


def write_parquet(path: Path, rows=ROWS, columns=TRIPLE_COLUMNS) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table({column: [row[i] for row in rows] for i, column in enumerate(columns)})
    pq.write_table(table, path)
    return path


@pytest.fixture
def parquet(tmp_path):
    return write_parquet(tmp_path / "triples.parquet")


def test_total_counts_every_row_including_duplicates(parquet, tmp_path):
    assert kg_stats(parquet, tmp_path / "out.json")["total"] == 4


def test_per_predicate_counts_with_keys_sorted(parquet, tmp_path):
    per_predicate = kg_stats(parquet, tmp_path / "out.json")["per_predicate"]
    assert per_predicate == {"associates_gene": 1, "palliates": 1, "treats": 2}
    assert list(per_predicate) == ["associates_gene", "palliates", "treats"]


def test_distinct_subjects_and_objects_are_counted_separately(parquet, tmp_path):
    stats = kg_stats(parquet, tmp_path / "out.json")
    assert stats["distinct_subjects"] == 2
    assert stats["distinct_objects"] == 3


def test_sources_are_distinct_and_sorted(parquet, tmp_path):
    assert kg_stats(parquet, tmp_path / "out.json")["sources"] == ["source-a", "source-b"]


def test_path_is_the_given_path_as_posix(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_parquet(Path("data") / "triples.parquet")
    assert kg_stats(Path("data") / "triples.parquet", Path("out.json"))["path"] == "data/triples.parquet"


def test_sha256_is_the_digest_of_the_file_bytes(parquet, tmp_path):
    expected = hashlib.sha256(parquet.read_bytes()).hexdigest()
    assert kg_stats(parquet, tmp_path / "out.json")["sha256"] == expected


def test_json_file_matches_return_value_in_parent_dirs_it_creates(parquet, tmp_path):
    out = tmp_path / "nested" / "results" / "kg.json"
    stats = kg_stats(parquet, out)
    text = out.read_text(encoding="utf-8")
    assert text.endswith("}\n")
    assert json.loads(text) == stats
    assert list(json.loads(text)["per_predicate"]) == ["associates_gene", "palliates", "treats"]
    assert text == json.dumps(stats, indent=2) + "\n"


def test_main_writes_the_out_file(parquet, tmp_path, monkeypatch, capsys):
    out = tmp_path / "kg.json"
    monkeypatch.setattr(sys, "argv", ["run_kg_stats", "--parquet", str(parquet), "--out", str(out)])
    main()
    assert json.loads(out.read_text(encoding="utf-8"))["total"] == 4
    assert len(capsys.readouterr().out.strip().splitlines()) == 1


def run_main_expecting_failure(monkeypatch, capsys, parquet: Path, out: Path) -> str:
    monkeypatch.setattr(sys, "argv", ["run_kg_stats", "--parquet", str(parquet), "--out", str(out)])
    with pytest.raises(SystemExit) as exit_info:
        main()
    assert exit_info.value.code == 1
    assert not out.exists()
    err = capsys.readouterr().err
    assert len(err.strip().splitlines()) == 1
    assert "Traceback" not in err
    return err


def test_main_missing_parquet_exits_1_with_one_line(tmp_path, monkeypatch, capsys):
    run_main_expecting_failure(monkeypatch, capsys, tmp_path / "missing.parquet", tmp_path / "kg.json")


def test_main_bad_columns_exits_1_with_one_line(tmp_path, monkeypatch, capsys):
    columns = ["subject", "predicate", "object", "scope", "source"]
    bad = write_parquet(tmp_path / "bad.parquet", columns=columns)
    run_main_expecting_failure(monkeypatch, capsys, bad, tmp_path / "kg.json")


def test_main_unreadable_parquet_exits_1_with_one_line(tmp_path, monkeypatch, capsys):
    garbage = tmp_path / "garbage.parquet"
    garbage.write_bytes(b"not a parquet file")
    run_main_expecting_failure(monkeypatch, capsys, garbage, tmp_path / "kg.json")
