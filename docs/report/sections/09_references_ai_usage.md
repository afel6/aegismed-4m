# Section 9 — References and AI usage

## 9.1 References

The sources cited anywhere in this report, in APA style and in alphabetical order. Each was checked on arXiv, the ACL
Anthology or the publisher's site, and the sections that cite it follow it in brackets. When a paper has both an arXiv
preprint and a published version, the entry is the version whose year the citing section gives, and names the other.

Chen, T., Kanatsoulis, C., & Leskovec, J. (2025). RelGNN: Composite message passing for relational deep learning. In
*Proceedings of the International Conference on Machine Learning (ICML 2025)*. PMLR.
https://proceedings.mlr.press/v267/chen25ad.html [Section 2, relational deep learning and AtlasKV]

dhimmel. (n.d.). *PharmacotherapyDB* [Data set]. GitHub. https://github.com/dhimmel/indications [Section 5.4]

dhimmel. (2016). *integrate* [Computer software]. GitHub. The files cited, at commit d482033:
[licenses/README.md](https://github.com/dhimmel/integrate/blob/d482033bcaa913a976faf4a6ee08497281c739c3/licenses/README.md),
[integrate.ipynb](https://github.com/dhimmel/integrate/blob/d482033bcaa913a976faf4a6ee08497281c739c3/integrate.ipynb)
and
[compile/DaG-association.ipynb](https://github.com/dhimmel/integrate/blob/d482033bcaa913a976faf4a6ee08497281c739c3/compile/DaG-association.ipynb)
[Section 5.4]

Du, Y., Li, C., Guo, R., Yin, X., Liu, W., Zhou, J., Bai, Y., Yu, Z., Yang, Y., Dang, Q., & Wang, H. (2020).
*PP-OCR: A practical ultra lightweight OCR system* (arXiv:2009.09941). arXiv. https://arxiv.org/abs/2009.09941
[Section 3]

Es, S., James, J., Espinosa-Anke, L., & Schockaert, S. (2023). *Ragas: Automated evaluation of retrieval augmented
generation* (arXiv:2309.15217). arXiv. https://arxiv.org/abs/2309.15217. Published in *Proceedings of EACL 2024:
System Demonstrations*, Association for Computational Linguistics, https://doi.org/10.18653/v1/2024.eacl-demo.16
[Section 3]

Fey, M., Hu, W., Huang, K., Lenssen, J. E., Ranjan, R., Robinson, J., Ying, R., You, J., & Leskovec, J. (2024).
Position: Relational deep learning—Graph representation learning on relational databases. In *Proceedings of the
International Conference on Machine Learning (ICML 2024)*. PMLR. https://proceedings.mlr.press/v235/fey24a.html
[Section 2, relational deep learning and AtlasKV]

hetio. (n.d.). *Hetionet: An integrative network of disease* [Data set]. GitHub. https://github.com/hetio/hetionet
[Section 2, relational deep learning and AtlasKV; Section 5.4]

Himmelstein, D. S., Lizee, A., Hessler, C., Brueggeman, L., Chen, S. L., Hadley, D., Green, A., Khankhanian, P., &
Baranzini, S. E. (2017). Systematic integration of biomedical knowledge prioritizes drugs for repurposing. *eLife*,
*6*, Article e26726. https://doi.org/10.7554/eLife.26726 [Section 2, relational deep learning and AtlasKV; Section 5.4]

Huang, H., Tsang, H. T., Bai, J., Peng, X., Zhang, G., & Song, Y. (2025). *AtlasKV: Augmenting LLMs with
billion-scale knowledge graphs in 20GB VRAM* (arXiv:2510.17934). arXiv. https://arxiv.org/abs/2510.17934. Published
in *International Conference on Learning Representations (ICLR 2026)*,
https://proceedings.iclr.cc/paper_files/paper/2026/hash/ca92ff06d973ece92cecc561757d500e-Abstract-Conference.html
[Section 2, relational deep learning and AtlasKV]

Huang, Y., Lv, T., Cui, L., Lu, Y., & Wei, F. (2022). LayoutLMv3: Pre-training for document AI with unified text and
image masking. In *Proceedings of the ACM International Conference on Multimedia (MM 2022)*. ACM.
https://doi.org/10.1145/3503161.3548112 (preprint: arXiv:2204.08387) [Section 3]

Jin, Q., Dhingra, B., Liu, Z., Cohen, W. W., & Lu, X. (2019). PubMedQA: A dataset for biomedical research question
answering. In *Proceedings of EMNLP-IJCNLP 2019*. Association for Computational Linguistics.
https://doi.org/10.18653/v1/D19-1259 (preprint: arXiv:1909.06146) [Section 5.1]

Kim, G., Hong, T., Yim, M., Nam, J., Park, J., Yim, J., Hwang, W., Yun, S., Han, D., & Park, S. (2022). OCR-free
document understanding transformer. In *Computer Vision – ECCV 2022*. Springer.
https://doi.org/10.1007/978-3-031-19815-1_29 (preprint: arXiv:2111.15664) [Section 3]

Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Küttler, H., Lewis, M., Yih, W.-t.,
Rocktäschel, T., Riedel, S., & Kiela, D. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. In
*Advances in Neural Information Processing Systems (NeurIPS 2020)*.
https://papers.nips.cc/paper/2020/hash/6b493230205f780e1bc26945df7481e5-Abstract.html (preprint: arXiv:2005.11401)
[Section 3]

qiaojin. (n.d.). *PubMedQA* [Data set]. Hugging Face. Retrieved December 4, 2026, from
https://huggingface.co/datasets/qiaojin/PubMedQA [Section 5.1]

Robinson, J., Ranjan, R., Hu, W., Huang, K., Han, J., Dobles, A., Fey, M., Lenssen, J. E., Yuan, Y., Zhang, Z., He,
X., & Leskovec, J. (2024). RelBench: A benchmark for deep learning on relational databases. In *Advances in Neural
Information Processing Systems (NeurIPS 2024), Datasets and Benchmarks Track*.
https://proceedings.nips.cc/paper_files/paper/2024/hash/25cd345233c65fac1fec0ce61d0f7836-Abstract-Datasets_and_Benchmarks_Track.html
[Section 2, relational deep learning and AtlasKV]

## 9.2 AI usage

Every pull request records the AI tools its author used in an AI usage table (Tool, What for, Part, Member, How
checked), and the same rows are kept in `docs/ai_usage/M<n>.md` for each member. The table below merges those files,
M1 to M8, row for row as their authors wrote them. A part M1 built in place of its owner is listed under that owner's
member id and says so in the row. Appendix A is the same table, merged again from the files each time the report is
built.

| Tool | What for | Part | Member | How checked |
|---|---|---|---|---|
| Claude Code (Opus 5.5) | Wrote the report build script: assembles docs/report/sections into REPORT.md, REPORT.html and REPORT.pdf (Edge headless), parses the AI usage and roles tables, and lists every section number not found in eval/results | scripts/build_report.py, scripts/report_md.py, scripts/report_numbers.py | M1 | Unit tests in tests/unit/test_build_report.py, test_report_md.py and test_report_numbers.py fail without the scripts and pass with them; full pytest run and ruff clean; ran the script on the sections and checked REPORT.pdf was written |
| Claude (Opus 5.5, Anthropic) | Drafted `src/data/load_ehr_data.py` from the M2 task card: synthetic cohort generator, clinic protocols, PubMedQA conversion and loader, database seeding and CLI | M2 code | M2 | Ran `tests/acceptance/test_m2_data.py` locally: 10 passed with Postgres up; ran `ruff check .`; read through the code and checked the readmission rate per clinic |
| Claude (Opus 5.5, Anthropic) | Drafted report Sections 1 (Problem & Scope) and 5.1 (Data) | M2 report | M2 | Checked every statement against the code and task card; checked the PubMedQA size and licence on the Hugging Face dataset card and the paper on arXiv (1909.06146); no measured numbers typed by hand |
| Claude Code (Opus 5.5) | Wrote the tenant-filtered Qdrant retrieval, the unfiltered baseline, the RAGAS 0.4 script and its unit tests; pulled the 30 questions verbatim from PubMedQA pqa_labeled with the datasets package | src/rag/tenant_rag.py, eval/baselines/vanilla_rag.py, eval/run_ragas.py, eval/data/rag_questions.jsonl | M3 | All 8 acceptance tests pass without the pending flag; full pytest run and ruff clean; RAGAS imports checked against the installed ragas 0.4.4; the RAGAS run itself not yet done (needs a NIM key) |
| Claude Code (Claude Opus 5.5) | Wrote the lab-report parser (`src/vision/vision_parser.py`) and the 10-image generator (`scripts/make_lab_images.py`) from the M4 task card, then the fixes from the PR review | M4 vision | M4 | `tests/acceptance/test_m4_vision.py` all PASSED; `ruff check .` clean; the review's error cases (non-text names, damaged images, huge numbers, deeply nested JSON) run by hand and each raised VisionParseError; RapidOCR run by hand on `lab_01.png` read every value |
| Claude Code (Claude Opus 5.5) | Drafted report Sections 3 (Alternative methods) and 5.3 (Vision) from the task card, the design spec and the result files | M4 report | M4 | Every number checked by a script against `eval/results/vision_accuracy.json`, `ragas_aegismed.json`, `ragas_vanilla.json`, `readmission_flat.json` and `rdl_graph.json`; every cited paper opened on arXiv |
| ChatGPT (GPT-6 Astra Pro, including parallel research and review agents) | Implemented the Hetionet builder, reviewed edge cases, and drafted the assigned report sections | Knowledge graph; RDL/AtlasKV literature; KG/VRAM report | M5 | Unmodified acceptance tests and repository suite; real-source build and independent review; unmeasured GPU results explicitly left pending |
| GitHub connector | Read the task, issues, frozen contracts, ownership rules, and repository access status; prepared submission | M5 repository workflow | M5 | Compared connector responses with the cloned repository and retained the allowed file scope |
| Web search and source browsing | Verified papers and Hetionet source provenance and historical license records | Report references and dataset attribution | M5 | Checked original papers on arXiv/publisher sites and official data repositories; included source links |
| Python/terminal tools (pytest, Ruff, PyArrow, Git) | Ran tests, lint, real-data conversion, reproducibility checks, and branch preparation | M5 implementation and validation | M5 | Saved actual command output and JSON diagnostics; checked exact schema, distinctness, shared scope, file size, and deterministic rebuild |
| Claude Code, run from the Claude app (model Claude Opus 5.5) | Wrote `src/sql/tenant_sql_charts.py` (schema prompt, fence stripping, chart rule, execution match), `eval/run_sql_accuracy.py` and the 20 questions with gold SQL in `eval/data/sql_questions.jsonl` | Code | M6 | 9/9 M6 acceptance tests pass, full suite and `ruff check` clean; every gold query and the prompt's worked examples run through M1's `guard_sql` and `make_run_sql` on Postgres 16 seeded by M2's `generate_cohort(…, 400, 42)` (1–31 rows each); I reviewed the prompt and the questions |
| Claude (Anthropic) | Wrote the first version of the UI, the API client, the audit table script and the 25 attack tests from docs/tasks/M7.md; ran the 25 attack tests for the security audit | `ui/app.py`, `ui/api_client.py`, `scripts/security_audit.py`, `tests/security/test_tenant_isolation.py` | M7 | M7 acceptance tests all pass; ruff clean; the app was run in a browser against a stand-in gateway; the attack tests were run against a local Postgres with a stand-in gateway, with each defence on and off, and against M1's gateway from main; I read and reviewed the code before opening the PR |
| Claude (Anthropic) | Drafted report Sections 8 and 9: the role table, who built each part, the reference list and the merged AI usage table | M7 report | M7 | Each "built by" checked against its merged pull request; each reference opened on arXiv, the ACL Anthology or the publisher's site; the AI usage table compared row by row with `docs/ai_usage/`; `scripts/report_numbers.py` run on both sections; the names are those of docs/ROLES.md, which M1 fills from the team's registration sheet; I read both sections before opening the PR |
| Claude Code (Opus 5.5) | M8 did not deliver, so M1 built the task as the owner's fallback: the flat-feature readmission baseline (features known at discharge, split by patient, rank AUROC, F1, weighted logistic regression per clinic) and the benchmark runner with the report tables | eval/baselines/flat_readmission.py, eval/run_all_benchmarks.py | M8 (built by M1) | All 11 acceptance tests in tests/acceptance/test_m8_readmission.py fail on the stubs and pass after the change, without the pending flag; full pytest run and ruff clean |
| OpenAI Codex | Drafted section 5.6 and generated the comparison table from the committed JSON results | docs/report/sections/05_6_readmission.md | M8 | Checked every numeric cell against its source and verified the shared patient split |
