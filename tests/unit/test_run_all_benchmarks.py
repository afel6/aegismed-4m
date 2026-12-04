from eval import run_all_benchmarks as runner
from eval import run_atlaskv_bench, run_kg_stats, run_rdl_graph, run_vision_bench

SCRIPTS = {
    "rdl_graph": run_rdl_graph,
    "kg_triples": run_kg_stats,
    "vision_accuracy": run_vision_bench,
    "atlaskv_cloud": run_atlaskv_bench,
}


def test_every_benchmark_writes_a_file_the_report_tables_show():
    assert list(runner.BENCHMARKS) == ["readmission_flat", *SCRIPTS]
    assert {f"{name}.json" for name in runner.BENCHMARKS} <= set(runner.RESULT_FILES)


def test_each_script_benchmark_runs_the_script_that_writes_the_file_named_by_its_key():
    for name, script in SCRIPTS.items():
        assert runner.BENCHMARKS[name] is script.main, name
        assert script.DEFAULT_OUT.as_posix() == f"eval/results/{name}.json", name
