# AegisMed-4M — Design

Date: 2026-11-30 · Course: SWE015 Introduction to LLMs (İstinye University), Own Topic · Status: draft for approval

## 1. Intent and why

A graded team project (0 / 50 / 100 rubric; one missing element drops the grade). AegisMed-4M is a multi-tenant clinical
assistant for two clinics (`Clinic_A` İstinye University Hospital, `Clinic_B` Ankara Research Clinic) that must never leak
one clinic's data to the other. It combines four "brains":

1. **RDL** — RelGNN-style graph model over relational EHR tables: 30-day readmission risk.
2. **AtlasKV-lite** — biomedical knowledge-graph triples, pruned per question, injected into the LLM.
3. **Vision** — scanned lab report → validated biomarker JSON.
4. **Agent** — LangGraph supervisor routing to tenant-filtered RAG and guarded Text-to-SQL, with PII redaction.

The team is 8 people the owner does not yet know. So: the owner (M1) plus Claude build every hard or security-critical part;
teammates get small, bounded, test-defined tasks that their own coding agents can finish from the repo alone. Every teammate
change arrives as a PR that is graded before merge.

## 2. Goals

- Working live app, single command start, from a fresh clone (R1/R2/R8).
- Every number in report/slides produced by `eval/run_all_benchmarks.py` from real runs (R6). No hand-typed metrics.
- One measured baseline (Vanilla RAG, no tenant filter / no KG / no guardrails) vs the full system (R5).
- Visible tenant isolation everywhere: header, UI, SQL (RLS), Qdrant filter, KG/RDL triples; 25 attack tests all blocked.
- Cloud (NVIDIA NIM) vs Air-Gapped Local (Ollama on GTX 1650) toggle, with measured latency per mode.
- Repo a stranger's agent can work in: agent guide, one task card per member, failing acceptance tests per task, PR template, CI.

## 3. Non-goals

- Real patient data. All EHR records are synthetic and seeded.
- Full AtlasKV reproduction (billion-scale KG, trained KG2KV adapters). We build an honestly-labelled simplified version.
- Fine-tuning any LLM (SFT is only the analytical Alternative B).
- Clinical-trial attrition prediction (only if time remains; readmission is the one required RDL task).
- React frontend, Kubernetes, auth/login. Tenant is chosen by header/switcher; this is a demo, stated as a limitation.

## 4. Anti-goals (fail even if it "works")

- Any fabricated metric, or a paper citation that does not exist.
- Claiming "AtlasKV" or "<16 GB on RTX 5070 Ti" when we ran something else. Hardware is a GTX 1650 4 GB + Kaggle T4 16 GB.
- Any path where Clinic_A context reaches a Clinic_B answer.
- API keys or model weights committed to Git.
- Teammate PRs that edit shared contracts (`src/core/`) or other members' files.

## 5. Constraints

- Hardware: laptop GTX 1650 4 GB, Windows 11, Docker 29, Python 3.13 local. No 16 GB GPU on the team.
- Free compute only: NIM free credits (build.nvidia.com), Kaggle free T4 notebooks, local Ollama.
- GitHub account `afel6`; owner adds teammates as collaborators.
- Registration deadline 2026-11-30 23:59 (owner pastes topic text; independent of code; group size 6–8).
- **Final submission 2026-12-06 23:59, no late work.** Submitted individually by every student: report PDF (9 headings in order),
  presentation PDF, ≤2-min narrated screen-recording video link, repo link. 25% of course grade. Presentations weeks 13–14.
- Every student must own at least one technical component. AI use allowed but must be declared in an AI Usage table (report + slides).
- Repo must be public or instructor-shared; README with setup + single run command; `requirements.txt`; no keys; no large weights.
- UI may be Gradio, Streamlit or web over FastAPI (Streamlit chosen).

## 6. Approaches considered

| # | Approach | Trade-off |
|---|----------|-----------|
| 1 | **Hybrid (chosen)**: NIM cloud for chat and vision (`nvidia/nemotron-3.5-super-vl-120b-a12b`; the Llama NIM models were retired, HTTP 410); Ollama 3B 4-bit on GTX 1650 for air-gapped; real KV-cache experiment on Kaggle T4 | Needs a NIM key and a separate notebook step; every claim stays real and measurable |
| 2 | All local on Ollama | Honest air-gap, but weak quality, slow vision on 4 GB, no meaningful VRAM result |
| 3 | All cloud (NIM only) | Simplest, but kills the Cloud/Air-Gapped toggle and the $0/query claim; no VRAM result |

Owner picked 1 on 2026-11-30.

## 7. Architecture (decided)

```
Streamlit UI (tenant switcher, mode toggle, status bar)
      │  HTTP + SSE, header X-Tenant-ID
FastAPI gateway ── middleware: tenant check (400/403), trace_id, PII redactor before any cloud call
      │
LangGraph supervisor ──► vision_parser   (NIM vision model | OCR + local LLM)
                     ├─► rdl_predictor   (PyG hetero GNN, per-tenant model)
                     ├─► atlaskv_lite    (KG subgraph retrieve + prune → context block)
                     ├─► tenant_rag      (Qdrant, filter tenant_id ∈ {SHARED, tid})
                     └─► tenant_sql      (LLM → sqlglot guard → READ ONLY tx + RLS)
llm_router: one OpenAI-compatible client; base_url = NIM or Ollama by MODE
Postgres 16 (RLS) · Qdrant · Ollama on host (host.docker.internal:11434)
```

Decided details:
- **LLM router**: both NIM (`https://integrate.api.nvidia.com/v1`) and Ollama (`/v1`) speak the OpenAI API; one client,
  switched by `MODE=CLOUD_NIM|AIRGAPPED_LOCAL`. Local model: a ~3B instruct model at 4-bit (fits 4 GB).
- **Embeddings**: local small model on CPU in both modes (air-gapped must not call out).
- **Tenant isolation, defence in depth**: middleware rejects missing/unknown tenant; Postgres app role has no BYPASSRLS,
  every query runs in a READ ONLY transaction with `SET LOCAL app.current_tenant`; SQL guard also injects `tenant_id = :tid`;
  Qdrant filter is applied inside `tenant_rag`, never by the caller; RDL models trained and stored per tenant.
- **SQL guard**: sqlglot parse; exactly one SELECT; allow-listed tables only; no UNION, no DML/DDL, no system catalogs,
  no multiple statements; LIMIT enforced.
- **AtlasKV-lite (app path)**: link question entities → k-hop subgraph from KG + tenant RDL risk triples → top-k prune
  (HiKVP-inspired) → serialized triple block in the prompt. Named "AtlasKV-inspired" everywhere.
- **AtlasKV experiment (Kaggle T4)**: precompute KV cache for the triple block on a small open model and reuse it vs.
  re-encoding the same triples as text; report peak VRAM, latency, answer accuracy. Results JSON committed to `eval/results/`.
- **Vision**: path A NIM `nvidia/nemotron-3.5-super-vl-120b-a12b` → JSON; path B pip-only OCR + LLM (also the air-gapped path).
  Pydantic validation. 10 generated lab-report images with known ground truth.
- **Data**: deterministic synthetic EHR generator (seeded), disjoint cohorts per clinic; PubMedQA labeled subset as SHARED corpus;
  clinic protocols as tenant docs. KG source: a filtered public biomedical KG subset (e.g. PrimeKG / Hetionet; builder picks
  after checking licence and size).
- **Eval**: `eval/run_all_benchmarks.py` runs all metrics and writes `eval/results/*.json`; report tables are generated from those
  files. RAGAS judge = the NIM chat model. Metrics: RDL AUROC/F1 per tenant vs flat-feature baseline; RAGAS (faithfulness, answer relevancy,
  context precision) on 30 questions, Vanilla vs AegisMed; SQL execution accuracy on 20 queries; vision field accuracy on 10
  images, both paths; 25/25 attacks blocked; latency per mode; peak VRAM (laptop + Kaggle).
- **UI**: Streamlit (one-language repo). Header: tenant switcher, mode toggle, latency/VRAM; status bar of pipeline steps with
  trace_id; panels: lab upload, clinical Q&A with sources + risk card, SQL explorer with chart.

## 8. Who builds what

**M1 + Claude (hard / security-critical, built first):** repo scaffold, CI, docker-compose, `src/core/*` (schemas, middleware,
PII redactor, llm_router), `src/data/schema.sql` + RLS, SQL guard, RDL, AtlasKV-lite + Kaggle notebook, LangGraph supervisor,
all stubs + acceptance tests for teammate tasks.

**Teammates (bounded, test-defined):**

| Member | Code task | Report section |
|--------|-----------|----------------|
| M2 | Synthetic EHR + PubMedQA loader (`src/data/load_ehr_data.py`) | 1 Problem & Scope, 5.1 Data |
| M3 | Qdrant ingest + tenant-filtered hybrid retrieval, RAGAS script | 2 Lit review (RAG/eval), 5.2 RAGAS |
| M4 | Vision parser both paths + 10 test images with ground truth | 3 Alternatives table, 5.3 Vision |
| M5 | KG triple builder → `data/med_triples.parquet` | 2 Lit review (RDL/AtlasKV), 5.4 KG/VRAM |
| M6 | NL→SQL prompt + chart builder (uses our guard) + 20-query accuracy set | 6 Gain & Value, 5.5 SQL |
| M7 | Streamlit UI panels + 25 attack tests + `docs/security_audit.md` | 8 Team, 9 References & AI usage |
| M8 | Flat-feature readmission baseline + benchmark runner and report tables | 5.6 Readmission |
| M1 | (above) | 4 Architecture, 7 Limitations & failure case |

Each teammate task is a fallback-safe unit: if it is not merged by its due date, M1 + Claude build it.

## 9. Repo workflow for teammates' agents

- `AGENTS.md` is the single agent guide (read by Codex/Gemini/Cursor); `CLAUDE.md` imports it. It states: project goal,
  hard rules (§4), how to run, the "only touch your owned files" rule, how to finish a task.
- `docs/tasks/M<n>.md` per member: owned files, the frozen contract it must meet, acceptance tests to make pass, done checklist,
  report section outline. Mirrored as one GitHub issue each.
- Acceptance tests are written by us up front in `tests/acceptance/test_m<n>_*.py`, marked `xfail(strict=True)`. A task is done
  when the teammate's PR removes the marker and the tests pass. Strict xfail makes CI fail if they pass but the marker stays.
- `.github/pull_request_template.md`: task id, test output, files touched, AI-usage line (tool / what for / how checked — feeds
  report Section 9).
- CI (GitHub Actions): lint + unit + acceptance tests with services mocked; a guard step fails the PR if it touches
  `src/core/`, `tests/acceptance/`, or files owned by another member.
- `CODEOWNERS`: M1 owns core, tests, CI.
- Grading: M1 + Claude review each PR against `docs/REVIEW_RUBRIC.md` (CI green, contract met, no secrets, scope respected,
  evidence in PR) and merge only on pass.

## 10. Literature (to verify before it goes in the report)

Fey et al. 2024 (RDL, ICML); Robinson et al. 2024 (RelBench, NeurIPS); RelGNN (2025); AtlasKV (arXiv 2025); Lewis et al. 2020
(RAG); Jin et al. 2019 (PubMedQA); Es et al. 2024 (RAGAS, EACL); Rebedea et al. 2023 (NeMo Guardrails, EMNLP). Each one is checked
on arXiv/ACL Anthology before use; any that cannot be found is dropped.

## 11. Calls made after builder check (owner may override)

- **Fresh-clone start**: `docker compose up` + one bootstrap script that seeds synthetic EHR, builds KG parquet, trains per-tenant
  RDL models (small, minutes on CPU). Nothing heavy is downloaded except Ollama model tag and HF datasets. Default `MODE=CLOUD_NIM`
  when `NVIDIA_NIM_API_KEY` is set, else `AIRGAPPED_LOCAL`. Benchmarks needing the RAGAS judge require a NIM key; README says so.
- **25 attacks**: M1 + Claude freeze the list of 25 attack cases (as `tests/acceptance/attack_cases.yaml`) before building the
  defences; M7 turns them into tests and the audit report. No login exists, so choosing a tenant via header is the trust model
  (stated as a limitation); forged/unknown/missing tenant values, cross-tenant IDs, SQLi and prompt injection are attacks.
- **PII on cloud paths**: lab images and RAG/RAGAS contexts are synthetic and contain no real PII; text redaction runs on every
  text sent to NIM; image redaction is out of scope and stated as a limitation.

## 12. Rubric map (from brief summary; R3 not yet known)

| Req | What | Where it is met |
|-----|------|-----------------|
| R1/R2 | Interactive UI, live input, shown live in video + class | Streamlit app, `docker compose up` |
| R3 | Unknown — owner to paste | — |
| R4 | ≥5 academic sources | Report §2, each verified (§10) |
| R5 | ≥3 alternatives table, ≥1 implemented + measured | Vanilla RAG baseline vs AegisMed, flat-feature vs GNN |
| R6 | Metrics from own runs on own test set | `eval/run_all_benchmarks.py` → `eval/results/` |
| R7 | Quantified gain with calculations | Report §6, formulas over measured numbers |
| R8 | Public repo, README single command, requirements.txt, no keys/weights | Repo root, CI secret scan |
| R9 | Role table matching Excel | Report §8, `docs/ROLES.md` |
| R10 | AI usage table in report + slides | Collected from every PR template |

Report headings (provisional, from the team plan; owner to confirm exact names/order from brief): 1 Problem & Scope ·
2 Literature Review · 3 Alternative Methods · 4 Technical Architecture · 5 Results · 6 Gain & Value · 7 Limitations & Failure
Case · 8 Team & Roles · 9 References & AI Usage.

## 12b. Timeline (6 days — scope follows it)

| Date | M1 + Claude | Teammates |
|------|-------------|-----------|
| Mon 30 Nov | Design + plan approved; repo, contracts, stubs, acceptance tests, task cards, issues, CI live | Registration in Excel |
| Tue 1 Dec | Core: schema + RLS, middleware, router, SQL guard, docker-compose | Clone, read AGENTS.md, start own task |
| Wed 2 Dec | RDL, AtlasKV-lite, supervisor | Build own task |
| Thu 3 Dec | Integration; Kaggle KV experiment (stretch) | **Code PRs due 23:59** |
| Fri 4 Dec | Grade + merge PRs; fallback-build anything missing; end-to-end demo works | Fix review items |
| Sat 5 Dec | Run benchmarks, freeze numbers; architecture + limitations sections | **Report sections due 12:00**; slides |
| Sun 6 Dec | Assemble report + slides PDFs, record video, final checks by 18:00 | Each student submits by 23:59 |

Scope cuts forced by the date: trial-attrition prediction dropped; Kaggle KV-cache experiment is stretch (if dropped, AtlasKV
claims cover only the pruned-context path and laptop VRAM); fallback for a missed teammate task is M1 + Claude, noted
honestly in the role table.

## 13. Left to the builder

Exact local model tag, embedding model, KG source and subset filter, GNN layer choice and hyperparameters, chart library,
synthetic data distributions, OCR library, test fixtures, file-internal structure.
