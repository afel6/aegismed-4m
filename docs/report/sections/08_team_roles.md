# Section 8 — Team and roles

This project was built by a team of eight. M1 owns the repository and built the core; members M2 to M8 each owned one
part and one or two report sections. Every part had a task card (`docs/tasks/M<n>.md`) with its contract and
acceptance tests, and the ownership check in CI (`docs/OWNERSHIP.yaml`) failed any pull request from a member's branch
that changed a file outside that member's part. M1 graded each member pull request with `docs/REVIEW_RUBRIC.md` and
merged those that passed.

## 8.1 Roles

The table follows `docs/ROLES.md`; GitHub logins come from `docs/OWNERSHIP.yaml`, and the members' names are in
Appendix B of the submitted PDF.

| Member | GitHub | Code task | Report sections |
|--------|--------|-----------|-----------------|
| M1 | `afel6` | Repository scaffold, CI, Docker Compose, the frozen contracts in `src/core/`, database schema with row-level security, SQL guard, PII redactor, LLM router, RDL readmission model, AtlasKV-lite (the Kaggle KV-cache experiment was dropped), LangGraph supervisor and gateway; the stubs and acceptance tests of every member task | Section 4 (Technical architecture); Section 7 (Limitations and Future Work) |
| M2 | `felbakary82-sys` | Synthetic EHR cohorts and PubMedQA loader | Section 1 (Problem and scope); Section 5.1 (Data) |
| M3 | `Yamfy` | Qdrant ingest, tenant-filtered retrieval and the RAGAS script (code built by M1, see Section 8.2) | Section 2A (Literature review: RAG and its evaluation); Section 5.2 (RAGAS evaluation) |
| M4 | `yousifaslan` | Lab-report parser, with a vision-model path and an OCR path, and the test images with their ground truth | Section 3 (Alternative methods); Section 5.3 (Vision) |
| M5 | `Abdulkader-Sabbagh` | Knowledge-graph triple builder | Section 2B (Literature review: relational deep learning and AtlasKV); Section 5.4 (Knowledge graph) |
| M6 | `mohdelsayedd` | Questions to SQL with charts, on M1's SQL guard, and the SQL accuracy question set | Section 6 (Gain and value); Section 5.5 (Natural-language SQL) |
| M7 | `9i0s` | Streamlit UI, API client, tenant-isolation attack tests and the security audit | Section 8 (Team and roles); Section 9 (References and AI usage) |
| M8 | `aahmad88ahmad-bit` | Flat-feature readmission baseline and the benchmark runner with the report tables (code built by M1, see Section 8.2) | Section 5.6 (Readmission baseline and graph model) |

## 8.2 Who built each component

The task cards give each part an owner. M1 built the code tasks of M3 and M8 as the fallback the task cards
provide, and both pull requests say so; M3 then added to the RAGAS question set, script and results. M1 also ran
M6's SQL accuracy script for its result file, which landed after the report deadline (Section 8.3). Every other part was built
by its owner. Each link opens the merged pull request, or the commit for the first commits
made before pull requests were used.

| Component | Owner | Built by | Pull request or commit |
|-----------|-------|----------|------------------------|
| Contracts, HTTP and SSE contract, database schema and row-level security, CI with the ownership and merge checks | M1 | M1 | [Contracts](https://github.com/afel6/aegismed-4m/commit/8b709ce); [Schema and RLS](https://github.com/afel6/aegismed-4m/commit/ea60db6); [CI](https://github.com/afel6/aegismed-4m/commit/e5ebdf9); [grade_pr.py](https://github.com/afel6/aegismed-4m/commit/074dd8b) |
| Gateway, tenant middleware, PII redactor, LLM router, SQL guard, RDL readmission model, AtlasKV-lite, LangGraph supervisor | M1 | M1 | [core-gateway](https://github.com/afel6/aegismed-4m/pull/34) (gateway, tenant check, PII redaction, router); [core-safe-sql](https://github.com/afel6/aegismed-4m/pull/18) (SQL guard and runner); [core-rdl](https://github.com/afel6/aegismed-4m/pull/32) (RDL model and AtlasKV-lite); [core-supervisor](https://github.com/afel6/aegismed-4m/pull/35) (supervisor and endpoints) |
| Benchmark scripts and result files for the RDL graph model, the lab-report reader, AtlasKV-lite and the knowledge-graph statistics | M1 | M1 | [core-kg-stats](https://github.com/afel6/aegismed-4m/pull/42); [core-benchmarks](https://github.com/afel6/aegismed-4m/pull/46); [core-results](https://github.com/afel6/aegismed-4m/pull/51) |
| Bootstrap script, container image and the report build script | M1 | M1 | [core-deploy](https://github.com/afel6/aegismed-4m/pull/36); [core-report-build](https://github.com/afel6/aegismed-4m/pull/55) |
| Synthetic EHR cohorts, clinic protocols and PubMedQA loader | M2 | M2 | [m2-data](https://github.com/afel6/aegismed-4m/pull/16) |
| Tenant-filtered retrieval, Vanilla RAG baseline, RAG question set and RAGAS script | M3 | **M1, in place of M3**; M3 then added the clinic-protocol questions and gave the script a judge reply limit, retries and the cross-clinic passage count | [core-m3-rag](https://github.com/afel6/aegismed-4m/pull/38); [m3-ragas](https://github.com/afel6/aegismed-4m/pull/53) |
| RAGAS results | M3 | M1 ran the first results; M3 reran them with the clinic-protocol questions | [core-ragas-results](https://github.com/afel6/aegismed-4m/pull/49); [m3-ragas](https://github.com/afel6/aegismed-4m/pull/53) |
| Lab-report parser and test images | M4 | M4 | [m4-vision](https://github.com/afel6/aegismed-4m/pull/25) |
| Knowledge-graph triple builder (Hetionet subset) | M5 | M5 | [m5-hetionet](https://github.com/afel6/aegismed-4m/pull/26) |
| Questions to SQL, charts and SQL accuracy question set | M6 | M6 | [m6-sql](https://github.com/afel6/aegismed-4m/pull/39) |
| SQL accuracy result | M6 | **M1, in place of M6**: ran M6's script on M6's question set; the result landed after the deadline | [core-fallback-sql-results](https://github.com/afel6/aegismed-4m/pull/72) |
| Streamlit UI, API client and tenant-isolation attack tests; the security audit from a run of those tests | M7 | M7; **M1 redesigned the interface for doctors** after the report deadline (the API client and the attack tests unchanged) | [m7-ui](https://github.com/afel6/aegismed-4m/pull/19); [m7-audit](https://github.com/afel6/aegismed-4m/pull/58); [core-ui-doctor](https://github.com/afel6/aegismed-4m/pull/89) |
| Flat-feature readmission baseline, benchmark runner and their results | M8 | **M1, in place of M8** | [core-m8-fallback](https://github.com/afel6/aegismed-4m/pull/50); [core-results](https://github.com/afel6/aegismed-4m/pull/51) |

## 8.3 Report sections M1 re-landed, wrote as fallback or edited

The report sections were due on Saturday 5 December at noon. After that deadline M1 finished the sections that were
not yet on main, as the task cards provide, brought one table up to date, wrote one definition in words, and later
made the edits that give the report every heading the course brief requires and links that work in the PDF:

| Section | Owner | What M1 did | Pull request |
|---------|-------|-------------|--------------|
| Section 2A (Literature review: RAG and its evaluation) and Section 5.2 (RAGAS evaluation) | M3 | **Re-landed** M3's text from M3's open pull request ([m3-report](https://github.com/afel6/aegismed-4m/pull/62)), with two small fixes: the Section 5.2 references heading and the wording of the retry count | [core-fallback-rag-report](https://github.com/afel6/aegismed-4m/pull/74) |
| Section 5.5 (Natural-language SQL) | M6 | **Wrote it as fallback** (M6 opened no report pull request) | [core-fallback-sql-report](https://github.com/afel6/aegismed-4m/pull/75) |
| Section 6 (Gain and value) | M6 | **Wrote it as fallback** | [core-fallback-gain-value](https://github.com/afel6/aegismed-4m/pull/76) |
| Section 3.3 (Results of the measured alternatives: the RAGAS table) | M4 | **Edited**: replaced the scores of the RAGAS run that M3's rerun ([m3-ragas](https://github.com/afel6/aegismed-4m/pull/53)) replaced with the scores of the current result files, as Section 5.2 gives them, and said the run now covers the clinic-protocol questions and counts the other clinic's passages | [core-report-section3](https://github.com/afel6/aegismed-4m/pull/81) |
| Section 5.6 (Readmission baseline and graph model) | M8 | **Edited**: wrote the readmission window in the first sentence in words ("thirty-day"), as the report's number rules ask for a definition, and wrote the long decimals of the results table to three decimal places so the table fits the printed page | [core-report-readmission-word](https://github.com/afel6/aegismed-4m/pull/84); [core-report-round-decimals](https://github.com/afel6/aegismed-4m/pull/88) |
| Section 2A (Literature review: RAG and its evaluation) | M3 | **Edited**: numbered the heading "Section 2A", so the two literature parts no longer share one number | [core-report-gaps](https://github.com/afel6/aegismed-4m/pulls?q=is%3Apr+head%3Acore-report-gaps) |
| Section 2B (Literature review: relational deep learning and AtlasKV) and Section 5.4 (Knowledge graph and context evaluation) | M5 | **Edited**: numbered the heading "Section 2B" and changed the reference to it in Section 5.4; replaced the links to repository files, which do not work in the PDF, with links to the same files on GitHub | [core-report-gaps](https://github.com/afel6/aegismed-4m/pulls?q=is%3Apr+head%3Acore-report-gaps) |
| Section 3 (Alternative methods) and Section 5.3 (Vision) | M4 | **Edited**: added Section 3.1.1, which weighs a commercial API against the open-weight models and justifies the choice; gave the Section 3.1 table one column per criterion and named the local model; said in Section 3.4 that only `CLOUD_NIM` has been measured; linked the result file of Section 5.3 on GitHub | [core-report-gaps](https://github.com/afel6/aegismed-4m/pulls?q=is%3Apr+head%3Acore-report-gaps) |
| Section 5.1 (Data) | M2 | **Edited**: added one sentence saying that the protocol texts are synthetic and the clinic names are labels only | [core-report-gaps](https://github.com/afel6/aegismed-4m/pulls?q=is%3Apr+head%3Acore-report-gaps) |
| Section 5.5 (Natural-language SQL) and Section 6 (Gain and value) | M6 | **Edited**: replaced the links to repository files with links to the same files on GitHub | [core-report-gaps](https://github.com/afel6/aegismed-4m/pulls?q=is%3Apr+head%3Acore-report-gaps) |
| Section 5.6 (Readmission baseline and graph model) | M8 | **Edited**: replaced the links to the result files with links to the same files on GitHub | [core-report-gaps](https://github.com/afel6/aegismed-4m/pulls?q=is%3Apr+head%3Acore-report-gaps) |

M1 also added this Section 8.3 and the new rows of Section 9.2 to M7's Sections 8 and 9, and named Section 5.2 in two
references of Section 9.1, and wrote the interface redesign into the UI row of the component table. On core-report-gaps M1 also changed the
section names in the Section 8.1 table and the tags of the Section 9.1 references to match the renamed headings
(Section 2A, Section 2B and Section 7). Every other section is its owner's own text. The re-landed, fallback and edited work is also
recorded in the owner's AI usage file, with the member written as "re-landed by M1", "built by M1" or "edited by M1".

The tools each member used to build their part, and how they checked the output, are in the AI usage table of
Section 9.
