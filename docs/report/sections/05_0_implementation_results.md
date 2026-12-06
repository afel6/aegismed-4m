# Section 5 — Implementation and Results

<!-- Owner: M1. Every measured number comes from a file in eval/results/; none is typed by hand. -->

This section reports how the system was built and what it measured on the team's own test sets. Section 5.1
describes the data, and each later subsection, from Section 5.2 to Section 5.6, gives one component's setup, test
set, metrics and results table. The summary table below gathers their main results in one place.

## Implementation

**Stack.** The system is written in Python. A FastAPI gateway (`src/api/`) serves the Streamlit interface
(`ui/`), and a LangGraph supervisor (`src/pipeline/supervisor.py`) runs each question through its steps. Clinic
records are in Postgres under row-level security (`src/data/schema.sql`), and documents are in Qdrant, embedded
with fastembed (`src/core/embedding.py`). The readmission model is built with PyTorch and PyTorch Geometric
(`src/rdl/`), and lab reports are read with RapidOCR on ONNX Runtime or with the vision model
(`src/vision/vision_parser.py`). One OpenAI-compatible client talks to NVIDIA NIM or to Ollama
(`src/core/llm_router.py`). Docker Compose runs the services `postgres`, `qdrant`, `bootstrap`, `api` and `ui`
(`docker-compose.yml`). Section 4 shows where each part runs and which model it uses.

**How the results were produced.** Each benchmark is a script under `eval/` that writes one result file to
`eval/results/`; no result is typed by hand. The runs that call a language model used `CLOUD_NIM` mode, with
`nvidia/nemotron-3.5-super-vl-120b-a12b` on NVIDIA NIM as the model; no result file records an
`AIRGAPPED_LOCAL` run (Section 7.1). `eval/run_all_benchmarks.py` collects the result files into
`eval/results/report_tables.md`. The attack suite is a pytest run of `tests/security/test_tenant_isolation.py`
whose JUnit file is `eval/results/security_junit.xml`; `scripts/security_audit.py` renders it as the table of
`docs/security_audit.md`.

## Summary of results

Each value is quoted from the result file named in its row: scores with more decimals are rounded half up to
three, and latencies and character counts to one. The section named in the first column gives the setup and the
full results.

| Component | Test set | Metric | Result | Source file |
|---|---|---|---|---|
| Retrieval (Section 5.2) | The RAGAS question set `eval/data/rag_questions.jsonl`, asked by both clinics | Faithfulness, answer relevancy and context precision: AegisMed retrieval against Vanilla RAG | 0.961, 0.833 and 0.939 against 0.964, 0.795 and 0.953 | `ragas_aegismed.json`, `ragas_vanilla.json` (`eval/run_ragas.py`) |
| Retrieval isolation (Section 5.2) | The same question set | Retrieved passages of the other clinic (`other_clinic_passages`) | 0 for AegisMed retrieval against 4 for Vanilla RAG | `ragas_aegismed.json`, `ragas_vanilla.json` (`eval/run_ragas.py`) |
| Lab-report reading (Section 5.3) | 10 lab images with 114 ground-truth fields | Field accuracy and mean latency per report | `VLM_NIM`: 1.0 (114 / 114 fields), 16,980.0 ms; `OCR_LLM`: 1.0 (114 / 114 fields), 3,047.1 ms | `vision_accuracy.json` (`eval/run_vision_bench.py`) |
| Knowledge-graph context (Section 5.4) | 20 questions over the Hetionet subset of 50,000 triples | Mean latency and mean prompt characters sent per question: pruned context against every triple | 1,054.8 ms against 1,852.6 ms; 1,384.6 against 6,795.5 characters | `atlaskv_cloud.json` (`eval/run_atlaskv_bench.py`), `kg_triples.json` (`eval/run_kg_stats.py`) |
| Natural-language SQL (Section 5.5) | 20 clinic questions | Execution accuracy | 1.0 | `sql_accuracy.json` (`eval/run_sql_accuracy.py`) |
| Readmission risk (Section 5.6) | 136 test admissions of `Clinic_A` and 146 of `Clinic_B`, split by patient with seed 42 | AUROC and F1: flat-feature baseline against graph model | `Clinic_A`: AUROC 0.772 against 0.626, F1 0.360 against 0.154; `Clinic_B`: AUROC 0.612 against 0.542, F1 0.326 against 0.281 | `readmission_flat.json` (`eval/baselines/flat_readmission.py`), `rdl_graph.json` (`eval/run_rdl_graph.py`) |
| Tenant isolation (Section 4.3) | The twenty-five attack cases of `tests/acceptance/attack_cases.yaml` | Attack tests passed | All twenty-five passed; none failed, errored or was skipped | `security_junit.xml` (`tests/security/test_tenant_isolation.py`; table in `docs/security_audit.md`) |

Two results need their caveat next to them. On these synthetic cohorts the flat-feature baseline scored higher
than the graph model for both clinics (Section 5.6). The attack-suite run used an in-memory Qdrant and the
repository's `HashEmbedder`, not the Qdrant server and the embedding model (Section 7.1).
