# Team roles

GitHub accounts come from `docs/OWNERSHIP.yaml`. Names and student IDs are not written in the repository's files;
they appear only in the submitted PDF. M1 keeps them in the `Name` and `Student ID` columns of
`docs/ROLES.local.md` (git-ignored). When that file exists, `scripts/build_report.py` prints each member's name and
student ID on the title page, adds a Name column to the role table of Report Section 8, and prints the table below
as Appendix B with a Name and a Student ID column; every other cell comes from this file. The group number,
team name, topic and video link reach the title page the same way, from `docs/FRONT.local.md` (git-ignored).
Report Section 8 copies this table.

| Member | GitHub | Code task | Report section |
|--------|--------|-----------|----------------|
| M1 | afel6 | Repo scaffold, CI, docker-compose, `src/core/*` (schemas, middleware, PII redactor, llm_router), `src/data/schema.sql` + RLS, SQL guard, RDL, AtlasKV-lite (the Kaggle KV-cache experiment was dropped), LangGraph supervisor, all stubs + acceptance tests for teammate tasks | 4 Technical architecture, 7 Limitations and future work |
| M2 | felbakary82-sys | Synthetic EHR + PubMedQA loader (`src/data/load_ehr_data.py`) | 1 Problem and scope, 5.1 Data |
| M3 | Yamfy | Qdrant ingest + tenant-filtered retrieval, RAGAS script (code built by M1, PR #38) | 2A Literature review (RAG and its evaluation) and 5.2 RAGAS evaluation (both written by M3, re-landed by M1) |
| M4 | yousifaslan | Vision parser both paths + 10 test images with ground truth | 3 Alternative methods, 5.3 Vision |
| M5 | Abdulkader-Sabbagh | KG triple builder → `data/med_triples.parquet` | 2B Literature review (relational deep learning and AtlasKV), 5.4 Knowledge graph and context evaluation |
| M6 | mohdelsayedd | NL→SQL prompt + chart builder (uses M1's SQL guard) + 20-query accuracy set | 6 Gain and value, 5.5 Natural-language SQL (both assigned to M6, written by M1 as fallback) |
| M7 | 9i0s | Streamlit UI panels + 25 attack tests + `docs/security_audit.md` | 8 Team and roles, 9 References and AI usage |
| M8 | aahmad88ahmad-bit | Flat-feature readmission baseline (`eval/baselines/flat_readmission.py`) + benchmark runner and report tables (`eval/run_all_benchmarks.py`) (code built by M1, PR #50) | 5.6 Readmission baseline and graph model |

Each member's task card is `docs/tasks/M<n>.md`. A member task not merged by its due date is built by M1, and
Section 8 names it as such.
