# AegisMed-4M

## For graders

Start everything with one command (Docker, and a `.env` copied from `.env.example`; details in
[Run the app](#run-the-app)):

```bash
docker compose up
```

The default mode is `AIRGAPPED_LOCAL`, which needs Ollama on the host: install Ollama and run `ollama pull qwen2.5:3b` before `docker compose up`. Or set `MODE=CLOUD_NIM` and your NVIDIA NIM key (`NVIDIA_NIM_API_KEY`) in `.env`.

Tests, with the Python 3.12 venv from [Setup](#setup) active (no Docker or network needed):

```bash
python -m pytest --ignore=tests/security
```

Attack tests, with the stack up and `POSTGRES_URL` and `POSTGRES_OWNER_URL` from `.env` set in the shell:

```bash
python -m pytest tests/security -v
```

Number check (lists every number in the report sections that is not found in `eval/results`):

```bash
python scripts/build_report.py --skip-pdf
```

After a "Title page items not set" line (the title-page files are git-ignored, so a fresh clone has none), it prints
`Numbers not found in eval/results: 161` and one line per number (161 on the submitted version). None of
them is a measured result: they are reference volumes, pages and DOIs, model and library versions (such as
"Claude Code (Opus 5.5)" in every AI usage row), pull request numbers, section and figure numbers written without the
word "Section", data-generator settings, file limits and question, image and test counts that are inputs, not
results. Every measured result of Sections 5, 6 and 7 is found in `eval/results`.

Results: [`eval/results/report_tables.md`](eval/results/report_tables.md), built from the files in `eval/results/`.
Every result that uses a language model comes from a `CLOUD_NIM` run; no `AIRGAPPED_LOCAL` run was benchmarked. The
readmission, knowledge-graph statistics and attack-test results use no language model.

A multi-tenant clinical assistant for two clinics, `Clinic_A` (İstinye University Hospital) and `Clinic_B` (Ankara
Research Clinic), that never lets one clinic's data reach the other clinic's answers. It is a team project for SWE015
Introduction to LLMs (İstinye University) and combines four parts:

1. **RDL**: a heterogeneous graph model (PyTorch Geometric `HeteroConv` with `SAGEConv`) over the relational EHR
   tables predicts thirty-day readmission risk.
2. **AtlasKV-lite**: AtlasKV-inspired biomedical knowledge-graph triples, pruned per question, go into the prompt.
3. **Vision**: a scanned lab report becomes validated biomarker JSON.
4. **Agent**: a LangGraph supervisor runs each question through a fixed chain of steps, including tenant-filtered
   retrieval and guarded text-to-SQL, with PII redaction.

It runs in two modes: `CLOUD_NIM` (NVIDIA NIM) and `AIRGAPPED_LOCAL` (Ollama on the local machine). All patient data
is synthetic.

## Architecture

The full diagrams, with each model's precision and where each part runs, are in Report Section 4.1
([`docs/report/sections/04_technical_architecture.md`](docs/report/sections/04_technical_architecture.md)). In short:

```
Streamlit UI (clinic switcher, mode toggle, chat per clinic with live pipeline steps, lab and insights tabs)
      │  HTTP + SSE, header X-Tenant-ID
FastAPI gateway ── middleware: tenant check (400/403), trace_id, body size limits
      ├─ /api/query      ──► LangGraph supervisor, a fixed chain of steps:
      │                      TENANT_VERIFIED → RDL_RISK (only with a patient_id; one GNN file per clinic)
      │                      → ATLASKV (pruned knowledge-graph triples) → RAG (Qdrant, tenant_id ∈ {SHARED, tid})
      │                      → SAFE_SQL (only for an analytic question) → PII_GUARDRAIL → ANSWER
      ├─ /api/lab-report ──► lab-report parser: VLM_NIM (image to the NIM vision model)
      │                      or OCR_LLM (RapidOCR text to the chat model, NIM or Ollama)
      └─ /api/sql        ──► text-to-SQL → sqlglot guard → READ ONLY transaction + RLS
Every model call: RedactingLLM (redacts text prompts in CLOUD_NIM; a VLM_NIM image is sent as it is)
                  → llm_router: one OpenAI-compatible client, base_url = NIM or Ollama by MODE
Postgres 16 (RLS) · Qdrant · Ollama on host (host.docker.internal:11434, chat only)
```

The HTTP and SSE contract is `docs/contracts/api.md`; the data models are `src/core/schemas.py`. An answer describes
the data as it was read for the request: what changes in the database while the model writes is not in it.

## Status

M1 updates this table as pull requests merge.

| Component | Where | Owner | Status |
|-----------|-------|-------|--------|
| Contracts: data models, constants, interfaces, test fakes | `src/core/` | M1 | Done, frozen |
| HTTP and SSE API contract | `docs/contracts/api.md` | M1 | Done, frozen |
| Database schema, roles and row-level security | `src/data/schema.sql`, `infra/postgres/`, `docker-compose.yml` | M1 | Done |
| CI, ownership check, merge check, PR template, review rubric | `.github/`, `scripts/check_ownership.py`, `scripts/grade_pr.py`, `docs/REVIEW_RUBRIC.md` | M1 | Done |
| Synthetic EHR + PubMedQA loader | `src/data/load_ehr_data.py` | M2 | Done |
| Tenant-filtered retrieval, Vanilla RAG baseline, RAG question set, RAGAS script | `src/rag/tenant_rag.py`, `eval/baselines/vanilla_rag.py`, `eval/data/rag_questions.jsonl`, `eval/run_ragas.py` | M3 | Done |
| Lab-report parser and test images | `src/vision/vision_parser.py`, `scripts/make_lab_images.py` | M4 | Done |
| Knowledge-graph triple builder | `src/kg/build_triples.py`, `data/med_triples.parquet` | M5 | Done |
| Questions to SQL, charts, SQL accuracy set | `src/sql/tenant_sql_charts.py`, `eval/run_sql_accuracy.py`, `eval/data/sql_questions.jsonl` | M6 | Done; accuracy result `eval/results/sql_accuracy.json` run by M1, landed after the deadline (#72) |
| Streamlit UI, API client, attack tests, security audit | `ui/`, `tests/security/`, `scripts/security_audit.py`, `docs/security_audit.md` | M7 | Done (#19, audit #58); CI runs the attack tests as a blocking step (#57) |
| Readmission baseline, benchmark runner | `eval/baselines/flat_readmission.py`, `eval/run_all_benchmarks.py` | M8 | Done (built by M1, #50) |
| FastAPI gateway, tenant middleware, PII redactor, LLM router | `src/api/app.py`, `src/core/tenancy.py`, `src/core/pii.py`, `src/core/llm_router.py` | M1 | Done |
| SQL guard, read-only SQL runner | `src/core/safe_sql.py`, `src/core/sql_parser.py`, `src/core/sql_runner.py` | M1 | Done |
| RDL readmission model | `src/rdl/` | M1 | Done |
| AtlasKV-lite | `src/atlaskv/context.py` | M1 | Done |
| LangGraph supervisor; query, SQL and lab-report endpoints | `src/pipeline/`, `src/api/deps.py`, `src/api/stream.py` | M1 | Done |
| Bootstrap script, container image, application services | `scripts/bootstrap.py`, `Dockerfile`, `docker-compose.yml` | M1 | Done; `docker compose build` builds the image from a fresh clone |

## Setup

Python 3.12, the version CI uses; 3.13 also passes the suite. Python 3.14 is not supported
(`requires-python = ">=3.12,<3.14"` in `pyproject.toml`): one PII test fails there, because its newer Unicode table
has a dash the redactor does not treat as a phone-number separator. On macOS or Linux use `python3.12 -m venv .venv`
and `.venv/bin/python`.

```bash
py -3.12 -m venv .venv
.venv/Scripts/python -m pip install -r requirements-dev.txt
.venv/Scripts/python -m pytest --ignore=tests/security
```

The tests need no network and no Docker; without `POSTGRES_URL` set, the integration tests are skipped. The attack
tests (`python -m pytest tests/security`) need Postgres (`POSTGRES_URL` and `POSTGRES_OWNER_URL`; they seed an empty
database themselves) and skip without `POSTGRES_URL`; CI runs them with
Postgres and Qdrant as their own step, and a failing one fails the job. For the local
services, copy the settings first, because the database passwords come from `.env` (never committed):

```bash
cp .env.example .env
docker compose up -d postgres qdrant
```

The integration tests run once `POSTGRES_URL` is set and need `POSTGRES_OWNER_URL` as well (both values are in
`.env`). Another Postgres on port 5432 or Qdrant on 6333 already running? Stop it, or set `POSTGRES_HOST_PORT` or
`QDRANT_HOST_PORT` in `.env` and change the port in the matching `.env` URLs.

`CLOUD_NIM` mode and the RAGAS benchmarks need an NVIDIA NIM key (`NVIDIA_NIM_API_KEY` in `.env`): each member gets
their own free key at https://build.nvidia.com and puts it only in their local `.env`. `AIRGAPPED_LOCAL` mode uses a
local Ollama at `OLLAMA_BASE_URL`.

## Run the app

Docker and, for the air-gapped mode, Ollama on the host (`ollama pull qwen2.5:3b`) are all it needs:

```bash
cp .env.example .env
docker compose up
```

Then open the UI at http://127.0.0.1:8501; the gateway answers at http://127.0.0.1:8000/api/health. Every port is
published on this machine only. After pulling new code use `docker compose up --build`.

Compose starts Postgres and Qdrant, then a one-shot `bootstrap` run, then the gateway and the UI. The bootstrap says
that each task starts and what it did. It adds only what is missing, so each later start finds everything "already
there" and the embedder "ready":

| Step | What it does |
|------|--------------|
| `seed` | puts both clinics' synthetic records into the database |
| `index` | puts the clinics' protocols and the shared PubMedQA corpus into Qdrant |
| `triples` | builds `data/med_triples.parquet` when it is missing; the repository and the image already hold it |
| `embedder` | downloads the embedding model, so that the service never has to |
| `train` | trains one readmission model per clinic on that clinic's rows |

`docker compose run --rm bootstrap python -m scripts.bootstrap --only seed train` runs some steps again, `--skip` leaves
some out. The gateway looks for the models when it starts: follow it with `docker compose restart api`.

**A part that cannot be built or loaded** does not stop the start. Its tasks say "not ready", the bootstrap still
succeeds, and the gateway and `/api/health` run without it. Every member's part is merged on `main`; after pulling new
code, `docker compose up --build` completes what was missing.

**The demo data** is there when the bootstrap says `seed: … rows added for Clinic_A, Clinic_B` or
`seed: already there for Clinic_A, Clinic_B`. Clinic_A's patients are `A-0001` to `A-0400`, Clinic_B's `B-0001` to
`B-0400`. There is no login: the clinic chosen in the UI is sent as `X-Tenant-ID`. Ask about `A-0001` as Clinic_B and
the gateway refuses with `403`. An answer describes the data as read for that request; a change made meanwhile is not
in it.

**Air-gapped mode** is the default (`MODE=AIRGAPPED_LOCAL`): the only model is the local Ollama. An air-gapped deployment
leaves `NVIDIA_NIM_API_KEY` empty, because the mode can be chosen per request (the `X-Mode` header, the UI's toggle) and a
key would make the cloud mode work. The first start needs the internet once: for the images, the embedding model and
PubMedQA. Later starts download nothing once every task says "already there" or "ready".

Without containers, with Postgres and Qdrant up and `.env` in place, each in its own terminal:

```bash
.venv/Scripts/python -m scripts.bootstrap
.venv/Scripts/python -m uvicorn --factory src.api.app:create_app --port 8000
.venv/Scripts/python -m streamlit run ui/app.py
```

### Troubleshooting

- **A port is taken** (5432, 6333, 8000 or 8501): stop the other program. For 5432 or 6333, set
  `POSTGRES_HOST_PORT` or `QDRANT_HOST_PORT` in `.env` and change the port in `POSTGRES_URL`, `POSTGRES_OWNER_URL` or
  `QDRANT_URL` to match. For 8000 or 8501, publish ours elsewhere with a `docker-compose.override.yml`, for example
  `ports: !override ["127.0.0.1:8010:8000"]` under `services: api:`.
- **`"models_loaded": false`**: Ollama is not running or has no `qwen2.5:3b`. Start it and run `ollama pull qwen2.5:3b`.
  On Linux it listens on 127.0.0.1 only, which a container cannot reach: start it with `OLLAMA_HOST=172.17.0.1` (the
  address of Docker's bridge by default; `ollama pull` needs it too).
- **The first start is slow**: it builds the image (PyTorch is most of it), downloads, indexes about 1000 documents on
  the CPU and trains two models. The gateway and the UI come up only after that; `docker compose logs -f bootstrap`
  shows where it is.
- **A bootstrap task failed**: its line says what to check. The gateway starts all the same, without that part. Fix the
  cause, then run `docker compose run --rm bootstrap` and `docker compose restart api`. A model file that cannot be
  used is deleted with `docker compose run --rm bootstrap rm models/rdl_Clinic_A.pt` (or `rdl_Clinic_B.pt`).
- **The database refuses the password**: the passwords of `.env` are set on the first start of an empty volume, and they
  are put into URLs: use letters, digits, `-`, `.`, `_` and `~` only. `docker compose down -v` starts over; it deletes the
  data, the index and the models, which the next start builds again.
- **A query is cut off**: Postgres has a 1 GB memory limit; a query that uses more is stopped and Postgres restarts.

## Team

Roles and task owners: [`docs/ROLES.md`](docs/ROLES.md). Members (and their coding agents) start at
[`AGENTS.md`](AGENTS.md). Only the repository owner merges into `main`.
