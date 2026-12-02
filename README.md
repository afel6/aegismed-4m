# AegisMed-4M

A multi-tenant clinical assistant for two clinics, `Clinic_A` (İstinye University Hospital) and `Clinic_B` (Ankara
Research Clinic), that never lets one clinic's data reach the other clinic's answers.

**AegisMed-4M is the next step after SovereignFin-3M.** SovereignFin-3M proved the pattern in finance: one question,
three engines, one cited answer — retrieval over documents, a knowledge graph, and a guarded database, routed by a
LangGraph supervisor. AegisMed-4M takes that same architecture into healthcare, where the stakes are higher: patient
data, strict isolation between clinics, and safety evidence, not just accuracy. It combines four parts:

1. **RDL**: a RelGNN-style graph model over the relational EHR tables predicts 30-day readmission risk.
2. **AtlasKV-lite**: AtlasKV-inspired biomedical knowledge-graph triples, pruned per question, go into the prompt.
3. **Vision**: a scanned lab report becomes validated biomarker JSON.
4. **Agent**: a LangGraph supervisor routes to tenant-filtered retrieval and guarded text-to-SQL, with PII redaction.

It started as a team project for SWE015 Introduction to LLMs (İstinye University), but it is built to outlive the
course: the same local-first, cited-answer, measured-everything discipline as SovereignFin-3M, applied to a domain
where a wrong or leaked answer costs far more than a wrong number. Every claim in this repo is meant to be measured —
RAGAS for retrieval, execution accuracy for SQL, and 25 attack tests for tenant isolation — not asserted.

It runs in two modes: `CLOUD_NIM` (NVIDIA NIM) and `AIRGAPPED_LOCAL` (Ollama on the local machine). All patient data
is synthetic.

## Architecture

```
Streamlit UI (tenant switcher, mode toggle, status bar)
      │  HTTP + SSE, header X-Tenant-ID
FastAPI gateway ── middleware: tenant check (400/403), trace_id, PII redactor before any cloud call
      │
LangGraph supervisor ──► vision_parser   (NIM 11B-Vision | OCR + local LLM)
                     ├─► rdl_predictor   (PyG hetero GNN, per-tenant model)
                     ├─► atlaskv_lite    (KG subgraph retrieve + prune → context block)
                     ├─► tenant_rag      (Qdrant, filter tenant_id ∈ {SHARED, tid})
                     └─► tenant_sql      (LLM → sqlglot guard → READ ONLY tx + RLS)
llm_router: one OpenAI-compatible client; base_url = NIM or Ollama by MODE
Postgres 16 (RLS) · Qdrant · Ollama on host (host.docker.internal:11434)
```

The HTTP and SSE contract is `docs/contracts/api.md`; the data models are `src/core/schemas.py`.

## Status

M1 updates this table as pull requests merge.

| Component | Where | Owner | Status |
|-----------|-------|-------|--------|
| Contracts: data models, constants, interfaces, test fakes | `src/core/` | M1 | Done, frozen |
| HTTP and SSE API contract | `docs/contracts/api.md` | M1 | Done, frozen |
| Database schema, roles and row-level security | `src/data/schema.sql`, `infra/postgres/`, `docker-compose.yml` | M1 | Done |
| CI, ownership check, merge check, PR template, review rubric | `.github/`, `scripts/check_ownership.py`, `scripts/grade_pr.py`, `docs/REVIEW_RUBRIC.md` | M1 | Done |
| Synthetic EHR + PubMedQA loader | `src/data/load_ehr_data.py` | M2 | In review — PR #16 |
| Tenant-filtered retrieval, Vanilla RAG baseline, RAGAS script | `src/rag/tenant_rag.py`, `eval/baselines/vanilla_rag.py`, `eval/run_ragas.py` | M3 | Stub; acceptance tests pending |
| Lab-report parser and test images | `src/vision/vision_parser.py`, `scripts/make_lab_images.py` | M4 | Stub; acceptance tests pending |
| Knowledge-graph triple builder | `src/kg/build_triples.py` | M5 | Stub; acceptance tests pending |
| Questions to SQL, charts, SQL accuracy set | `src/sql/tenant_sql_charts.py`, `eval/run_sql_accuracy.py` | M6 | Stub; acceptance tests pending |
| Streamlit UI, API client, security audit | `ui/`, `scripts/security_audit.py` | M7 | In review — PR #19 |
| FastAPI gateway, tenant middleware, PII redactor, LLM router | — | M1 | Lands with the core plan |
| SQL guard | — | M1 | In review — PR #18 (draft) |
| RDL readmission model | — | M1 | Lands with the core plan |
| AtlasKV-lite | — | M1 | Lands with the core plan |
| LangGraph supervisor | — | M1 | Lands with the core plan |
| Benchmark runner (`eval/run_all_benchmarks.py`) | — | M1 | Lands with the core plan |

## Setup

Python 3.12. On macOS or Linux use `python3.12 -m venv .venv` and `.venv/bin/python`.

```bash
py -3.12 -m venv .venv
.venv/Scripts/python -m pip install -r requirements-dev.txt
.venv/Scripts/python -m pytest --ignore=tests/security
```

The tests need no network and no Docker; without `POSTGRES_URL` set, the integration tests are skipped. For the local
services, copy the settings first, because the database passwords come from `.env` (never committed):

```bash
cp .env.example .env
docker compose up -d postgres qdrant
```

The integration tests run once `POSTGRES_URL` is set and need `POSTGRES_OWNER_URL` as well (both values are in
`.env`). Another Postgres on port 5432 or Qdrant on 6333 already running? Stop it, or publish ours on another host
port with a compose override file and change the port in your `.env` URLs.

`CLOUD_NIM` mode and the RAGAS benchmarks need an NVIDIA NIM key (`NVIDIA_NIM_API_KEY` in `.env`): each member gets
their own free key at https://build.nvidia.com and puts it only in their local `.env`. `AIRGAPPED_LOCAL` mode uses a
local Ollama at `OLLAMA_BASE_URL`.

**Run the app:** the full app run command lands with the core plan.

## Team

Roles and task owners: [`docs/ROLES.md`](docs/ROLES.md). Members (and their coding agents) start at
[`AGENTS.md`](AGENTS.md). Only the repository owner merges into `main`.
