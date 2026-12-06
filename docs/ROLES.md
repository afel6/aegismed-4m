# Team roles

GitHub accounts come from `docs/OWNERSHIP.yaml`. Names are not kept in this public repository: M1 keeps the same
table with `Name` and `Student ID` columns in `docs/ROLES.local.md` (git-ignored), and `scripts/build_report.py`
prints each member's name and student ID on the title page and that file as Appendix B when it exists, so the names
appear only in the submitted PDF. The group number, team name, topic and video link reach the title page the same
way, from `docs/FRONT.local.md` (git-ignored). Report Section 8 copies this table.

| Member | GitHub | Code task | Report section |
|--------|--------|-----------|----------------|
| M1 | afel6 | Repo scaffold, CI, docker-compose, `src/core/*` (schemas, middleware, PII redactor, llm_router), `src/data/schema.sql` + RLS, SQL guard, RDL, AtlasKV-lite (the Kaggle KV-cache experiment was dropped), LangGraph supervisor, all stubs + acceptance tests for teammate tasks | 4 Architecture, 7 Limitations & failure case |
| M2 | felbakary82-sys | Synthetic EHR + PubMedQA loader (`src/data/load_ehr_data.py`) | 1 Problem & Scope, 5.1 Data |
| M3 | Yamfy | Qdrant ingest + tenant-filtered retrieval, RAGAS script (code built by M1, PR #38) | 2 Lit review (RAG/eval), 5.2 RAGAS |
| M4 | yousifaslan | Vision parser both paths + 10 test images with ground truth | 3 Alternatives table, 5.3 Vision |
| M5 | Abdulkader-Sabbagh | KG triple builder → `data/med_triples.parquet` | 2 Lit review (RDL/AtlasKV), 5.4 KG/VRAM |
| M6 | mohdelsayedd | NL→SQL prompt + chart builder (uses M1's SQL guard) + 20-query accuracy set | 6 Gain & Value, 5.5 SQL |
| M7 | 9i0s | Streamlit UI panels + 25 attack tests + `docs/security_audit.md` | 8 Team, 9 References & AI usage |
| M8 | aahmad88ahmad-bit | Flat-feature readmission baseline (`eval/baselines/flat_readmission.py`) + benchmark runner and report tables (`eval/run_all_benchmarks.py`) (code built by M1, PR #50) | 5.6 Readmission |

Each member's task card is `docs/tasks/M<n>.md`. A member task not merged by its due date is built by M1, and
Section 8 names it as such.
