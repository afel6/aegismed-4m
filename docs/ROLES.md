# Team roles

M1 fills in each name and GitHub account from the team's registration sheet; report Section 8 copies this table.

| Member | Name | GitHub | Code task | Report section |
|--------|------|--------|-----------|----------------|
| M1 | TBD | TBD | Repo scaffold, CI, docker-compose, `src/core/*` (schemas, middleware, PII redactor, llm_router), `src/data/schema.sql` + RLS, SQL guard, RDL, AtlasKV-lite + Kaggle notebook, LangGraph supervisor, all stubs + acceptance tests for teammate tasks | 4 Architecture, 7 Limitations & failure case |
| M2 | TBD | TBD | Synthetic EHR + PubMedQA loader (`src/data/load_ehr_data.py`) | 1 Problem & Scope, 5.1 Data |
| M3 | TBD | TBD | Qdrant ingest + tenant-filtered hybrid retrieval, RAGAS script | 2 Lit review (RAG/eval), 5.2 RAGAS |
| M4 | TBD | TBD | Vision parser both paths + 10 test images with ground truth | 3 Alternatives table, 5.3 Vision |
| M5 | TBD | TBD | KG triple builder → `data/med_triples.parquet` | 2 Lit review (RDL/AtlasKV), 5.4 KG/VRAM |
| M6 | TBD | TBD | NL→SQL prompt + chart builder (uses M1's SQL guard) + 20-query accuracy set | 6 Gain & Value, 5.5 SQL |
| M7 | TBD | TBD | Streamlit UI panels + 25 attack tests + `docs/security_audit.md` | 8 Team, 9 References & AI usage |
| M8 | TBD | TBD | Flat-feature readmission baseline (`eval/baselines/flat_readmission.py`) + benchmark runner and report tables (`eval/run_all_benchmarks.py`) | 5.6 Readmission |

Each member's task card is `docs/tasks/M<n>.md`. A member task not merged by its due date is built by M1, and
Section 8 names it as such.
