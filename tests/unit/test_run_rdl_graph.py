import json
import re
import shutil
import subprocess
import sys

import numpy as np
import pytest

from eval import run_rdl_graph as module
from eval.bench_common import error_name, run_info, summary_ms, write_json
from eval.run_rdl_graph import main, rdl_graph, split_by_patient
from src.core.constants import TENANTS

RUN = {"git_commit": "a" * 40, "git_dirty": False, "timestamp_utc": "2026-01-01T00:00:00Z"}


def interleaved_ids(n_patients: int, rows_each: int = 4) -> list[str]:
    return [f"P{i % n_patients:03d}" for i in range(n_patients * rows_each)]


def test_split_12_patients_puts_exactly_3_on_the_test_side():
    ids = interleaved_ids(12)
    _, test = split_by_patient(ids, 42)
    assert len({ids[i] for i in test}) == 3


def test_split_2_patients_gives_1_test_patient():
    ids = interleaved_ids(2)
    _, test = split_by_patient(ids, 42)
    assert len({ids[i] for i in test}) == 1


def test_split_3_patients_gives_1_test_patient():
    ids = interleaved_ids(3)
    _, test = split_by_patient(ids, 42)
    assert len({ids[i] for i in test}) == 1


@pytest.mark.parametrize("ids", [[], ["P1"], ["P1", "P1", "P1"]])
def test_split_fewer_than_2_patients_raises_value_error(ids):
    with pytest.raises(ValueError):
        split_by_patient(ids, 42)


def test_split_every_row_on_exactly_one_side_both_ascending():
    ids = interleaved_ids(12)
    train, test = split_by_patient(ids, 42)
    assert train == sorted(train)
    assert test == sorted(test)
    assert sorted(train + test) == list(range(len(ids)))
    assert not set(train) & set(test)


def test_split_no_patient_on_both_sides():
    ids = interleaved_ids(12)
    train, test = split_by_patient(ids, 42)
    assert not {ids[i] for i in train} & {ids[i] for i in test}


def test_split_same_seed_gives_same_split():
    ids = interleaved_ids(12)
    assert split_by_patient(ids, 7) == split_by_patient(ids, 7)


@pytest.mark.parametrize("seed", [0, 1, 42, 43, 12345])
def test_split_test_patients_follow_default_rng_permutation_of_sorted_ids(seed):
    ids = interleaved_ids(12)
    unique = sorted(set(ids))
    expected = {unique[i] for i in np.random.default_rng(seed).permutation(len(unique))[:3]}
    _, test = split_by_patient(ids, seed)
    assert {ids[i] for i in test} == expected


def test_split_with_share_half_uses_round_of_share_times_n():
    ids = interleaved_ids(10)
    unique = sorted(set(ids))
    expected = {unique[i] for i in np.random.default_rng(5).permutation(10)[:5]}
    _, test = split_by_patient(ids, 5, 0.5)
    assert {ids[i] for i in test} == expected


def test_split_share_near_one_still_leaves_one_train_patient():
    ids = interleaved_ids(5)
    train, _ = split_by_patient(ids, 42, 0.99)
    assert len({ids[i] for i in train}) == 1


def test_split_seeds_42_and_43_give_different_test_sets_for_40_patients():
    ids = interleaved_ids(40, 2)
    test_42 = {ids[i] for i in split_by_patient(ids, 42)[1]}
    test_43 = {ids[i] for i in split_by_patient(ids, 43)[1]}
    assert test_42 != test_43


def test_split_ignores_row_order_and_rows_per_patient():
    ids = interleaved_ids(12)
    base = {ids[i] for i in split_by_patient(ids, 42)[1]}
    reordered = list(reversed(ids)) + ["P003"] * 9
    assert {reordered[i] for i in split_by_patient(reordered, 42)[1]} == base


class FakeTrain:
    def __init__(self):
        self.calls = []

    def __call__(self, cohorts, out_dir, seed, split=None):
        self.calls.append({"cohorts": cohorts, "dir": out_dir, "seed": seed, "split": split})
        (out_dir / "rdl_graph.json").write_text("junk", encoding="utf-8")
        return {"Clinic_A": {"auc": 0.7, "n": 1}, "Clinic_B": {"auc": 0.6, "n": 2}}


def test_rdl_graph_calls_train_with_split_function_seed_and_cohorts(tmp_path):
    fake, cohorts = FakeTrain(), {"Clinic_A": [], "Clinic_B": []}
    rdl_graph(cohorts, tmp_path / "out.json", 9, dict(RUN), train=fake)
    (call,) = fake.calls
    assert call["split"] is split_by_patient
    assert call["seed"] == 9
    assert call["cohorts"] is cohorts


def test_rdl_graph_trains_in_a_separate_dir_and_leaves_only_out_beside_out(tmp_path):
    fake, out = FakeTrain(), tmp_path / "out.json"
    rdl_graph({}, out, 42, dict(RUN), train=fake)
    assert fake.calls[0]["dir"] != out.parent
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out.json", "out_run.json"]


def test_rdl_graph_file_holds_only_the_clinic_entries_and_the_run_block_sits_beside_it(tmp_path):
    out = tmp_path / "out.json"
    result = rdl_graph({}, out, 11, dict(RUN), train=FakeTrain())
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data == {"Clinic_A": {"auc": 0.7, "n": 1}, "Clinic_B": {"auc": 0.6, "n": 2}}
    run = json.loads((tmp_path / "out_run.json").read_text(encoding="utf-8"))
    assert run["results_file"] == "out.json"
    for key, value in RUN.items():
        assert run[key] == value
    assert run["seed"] == 11
    assert run["test_share"] == 0.25
    assert run["n_patients"] == 400
    assert run["cohort_seed"] == 42
    assert run["benchmark"] == "rdl_graph"
    assert result == data


def test_rdl_graph_does_not_mutate_the_run_dict(tmp_path):
    run = dict(RUN)
    rdl_graph({}, tmp_path / "out.json", 42, run, train=FakeTrain())
    assert run == RUN


def test_summary_ms_of_three_values():
    assert summary_ms([1.0, 2.0, 6.0]) == {"n": 3, "mean": 3.0, "median": 2.0}


def test_summary_ms_of_nothing_has_none_mean_and_median():
    assert summary_ms([]) == {"n": 0, "mean": None, "median": None}


def test_error_name_joins_error_and_cause_without_message():
    try:
        try:
            raise KeyError("secret-inner")
        except KeyError as inner:
            raise RuntimeError("secret-outer") from inner
    except RuntimeError as outer:
        name = error_name(outer)
    assert name == "RuntimeError <- KeyError"
    assert "secret" not in name


def test_error_name_without_cause_is_just_the_type_name():
    assert error_name(ValueError("secret")) == "ValueError"


def test_write_json_refuses_nan_and_writes_nothing_valid(tmp_path):
    with pytest.raises(ValueError):
        write_json(tmp_path / "x.json", {"a": float("nan")})


def test_write_json_makes_parents_indents_and_ends_with_newline(tmp_path):
    out = tmp_path / "a" / "b" / "x.json"
    write_json(out, {"k": [1]})
    text = out.read_bytes().decode("utf-8")
    assert text == json.dumps({"k": [1]}, indent=2) + "\n"
    assert b"\r" not in out.read_bytes()


def test_run_info_has_commit_dirty_flag_and_utc_timestamp(tmp_path, monkeypatch):
    if shutil.which("git") is None:
        pytest.skip("git is not installed")

    def git(*args):
        return subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    git("init")
    tracked = tmp_path / "a.txt"
    tracked.write_text("one", encoding="utf-8")
    git("add", "a.txt")
    git("commit", "-m", "init")
    monkeypatch.chdir(tmp_path)

    info = run_info()
    assert info["git_commit"] == git("rev-parse", "HEAD")
    assert re.fullmatch(r"[0-9a-f]{40}", info["git_commit"])
    assert info["git_dirty"] is False
    assert info["timestamp_utc"].endswith("Z")

    (tmp_path / "new.txt").write_text("x", encoding="utf-8")
    assert run_info()["git_dirty"] is False

    tracked.write_text("two", encoding="utf-8")
    assert run_info()["git_dirty"] is True


def patch_main(monkeypatch, generated):
    def fake_generate(tenant, n, seed):
        generated.append((tenant, n, seed))
        return []

    monkeypatch.setattr(module, "generate_cohort", fake_generate)
    monkeypatch.setattr(rdl_graph, "__defaults__", (FakeTrain(),))
    monkeypatch.setattr(module, "run_info", lambda: dict(RUN))


def test_main_generates_each_tenant_cohort_and_writes_out(tmp_path, monkeypatch, capsys):
    generated, out = [], tmp_path / "rdl.json"
    patch_main(monkeypatch, generated)
    monkeypatch.setattr(sys, "argv", ["run_rdl_graph", "--out", str(out)])
    main()
    assert generated == [(tenant, 400, 42) for tenant in TENANTS]
    assert set(json.loads(out.read_text(encoding="utf-8"))) == {"Clinic_A", "Clinic_B"}
    run = json.loads((tmp_path / "rdl_run.json").read_text(encoding="utf-8"))
    assert run["seed"] == 42
    for key, value in RUN.items():
        assert run[key] == value
    assert len(capsys.readouterr().out.strip().splitlines()) == 1


def test_main_out_under_a_file_exits_1_with_one_line(tmp_path, monkeypatch, capsys):
    blocker = tmp_path / "blocker"
    blocker.write_text("x", encoding="utf-8")
    patch_main(monkeypatch, [])
    monkeypatch.setattr(sys, "argv", ["run_rdl_graph", "--out", str(blocker / "rdl.json")])
    with pytest.raises(SystemExit) as exit_info:
        main()
    assert exit_info.value.code == 1
    err = capsys.readouterr().err
    assert len(err.strip().splitlines()) == 1
    assert "Traceback" not in err
