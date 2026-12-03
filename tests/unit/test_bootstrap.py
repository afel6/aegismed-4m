"""The run of scripts/bootstrap.py: which steps run, what each line says, and the exit code."""

import sys

import pytest
from bootstrap_parts import MEMBER_PARTS, SECRET, Parts, part_environment

from scripts import bootstrap
from scripts.bootstrap import NotReady, StepFailed, Task, main

ORDER = ["seed", "index", "triples", "embedder", "train"]


@pytest.fixture(autouse=True)
def environment(monkeypatch, tmp_path):
    with part_environment(monkeypatch, tmp_path):
        yield


@pytest.fixture
def ran(monkeypatch):
    """The names of the stand-in steps that ran, in order."""
    names = []

    def step(name):
        def run(settings):
            names.append(name)
            return "done"

        return (Task(name, run, "check nothing"),)

    monkeypatch.setattr(bootstrap, "STEPS", {name: step(name) for name in ORDER})
    return names


def _install(monkeypatch, *runs):
    """Steps "s0", "s1", ... with one task each."""
    steps = {f"s{i}": (Task(f"s{i}", run, "check the server"),) for i, run in enumerate(runs)}
    monkeypatch.setattr(bootstrap, "STEPS", steps)


def _raises(error):
    def run(settings):
        raise error

    return run


def test_the_steps_are_those_of_the_design_in_its_order():
    assert list(bootstrap.STEPS) == ORDER


def test_every_step_runs_in_order(ran):
    assert main([]) == 0
    assert ran == ORDER


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        (["--only", "train", "seed"], ["seed", "train"]),
        (["--only", "triples", "--only", "index"], ["index", "triples"]),
        (["--skip", "index", "embedder"], ["seed", "triples", "train"]),
        (["--only", "seed", "train", "--skip", "seed"], ["train"]),
    ],
)
def test_only_and_skip_pick_steps_and_keep_the_order(ran, arguments, expected):
    assert main(arguments) == 0
    assert ran == expected


@pytest.mark.parametrize("option", ["--only", "--skip"])
def test_an_unknown_step_name_is_refused_before_anything_runs(ran, option, capsys):
    with pytest.raises(SystemExit) as stop:
        main([option, "seeds"])
    assert stop.value.code == 2 and ran == []
    assert "seeds" in capsys.readouterr().err


def test_each_task_says_that_it_starts_and_what_it_did(monkeypatch, capsys):
    _install(monkeypatch, lambda settings: "already there")
    assert main([]) == 0
    assert capsys.readouterr().out.splitlines() == ["s0: started", "s0: already there"]


def test_an_unfinished_member_part_is_not_ready_and_the_run_goes_on(monkeypatch, capsys):
    _install(monkeypatch, _raises(NotImplementedError("M2: see the card")), lambda settings: "done")
    assert main([]) == 0
    out, err = capsys.readouterr()
    assert out.splitlines()[1] == "s0: not ready, test_bootstrap.py is not finished yet"
    assert out.splitlines()[3] == "s1: done"
    assert err == ""


def test_a_task_that_waits_for_another_part_is_not_ready(monkeypatch, capsys):
    _install(monkeypatch, _raises(NotReady("there is nothing to train on yet")))
    assert main([]) == 0
    assert "s0: not ready, there is nothing to train on yet" in capsys.readouterr().out.splitlines()


def test_a_failure_is_one_friendly_line_and_the_run_goes_on(monkeypatch, capsys):
    secret = RuntimeError(f"connection to postgresql://aegis_app:{SECRET}@db:5432/aegismed failed")
    _install(monkeypatch, _raises(secret), lambda settings: "done")
    assert main([]) == 1
    out, err = capsys.readouterr()
    assert err.splitlines() == ["s0: failed (RuntimeError), check the server"]
    assert out.splitlines()[-1] == "s1: done"


def test_a_failure_the_script_words_itself_is_shown_as_worded(monkeypatch, capsys):
    _install(monkeypatch, _raises(StepFailed("POSTGRES_OWNER_URL is not set")))
    assert main([]) == 1
    assert capsys.readouterr().err.splitlines() == ["s0: failed, POSTGRES_OWNER_URL is not set"]


def test_a_part_that_ends_the_program_is_a_failure_of_its_step_only(monkeypatch, capsys):
    _install(monkeypatch, _raises(SystemExit(f"no server at {SECRET}")), lambda settings: "done")
    assert main([]) == 1
    out, err = capsys.readouterr()
    assert err.splitlines() == ["s0: failed (SystemExit), check the server"]
    assert out.splitlines()[-1] == "s1: done"


def test_what_a_library_writes_to_stderr_is_not_shown(monkeypatch, capsys):
    def noisy(settings):
        print(f"retrying http://user:{SECRET}@hub/", file=sys.stderr)
        raise TimeoutError

    _install(monkeypatch, noisy)
    assert main([]) == 1
    assert capsys.readouterr().err.splitlines() == ["s0: failed (TimeoutError), check the server"]


def test_the_exit_code_counts_every_failure_not_only_the_last(monkeypatch):
    _install(monkeypatch, _raises(ValueError()), lambda settings: "done", lambda settings: "done")
    assert main([]) == 1


def test_a_setting_that_cannot_be_used_ends_the_run_with_one_line(monkeypatch, ran):
    monkeypatch.setenv("MODE", "OFFLINE")
    with pytest.raises(SystemExit) as stop:
        main([])
    assert ran == [] and str(stop.value.code).startswith("Invalid setting MODE")


def test_with_every_member_part_unfinished_the_run_succeeds(monkeypatch, capsys):
    parts = Parts(monkeypatch)
    parts.write_triples()

    def unfinished(*args, **kwargs):
        raise NotImplementedError("see the card")

    for name in MEMBER_PARTS:
        monkeypatch.setattr(name, unfinished)

    assert main([]) == 0
    out, err = capsys.readouterr()
    results = dict(line.split(": ", 1) for line in out.splitlines() if not line.endswith(": started"))
    assert err == ""
    assert {name for name, result in results.items() if result.startswith("not ready")} == {
        "seed",
        "index protocols",
        "index PubMedQA",
        "train Clinic_A",
        "train Clinic_B",
    }
    assert results["triples"].startswith("already there")
    assert results["embedder"] == "ready"
