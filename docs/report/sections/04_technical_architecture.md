# Section 4 — Technical architecture

<!-- Owner: M1. Every measured number comes from a file in eval/results/; none is typed by hand. -->

The system is one FastAPI gateway that answers a clinician of one clinic at a time (`Clinic_A` or `Clinic_B`).
A LangGraph supervisor runs each question through a fixed chain of steps: readmission risk, AtlasKV-inspired
knowledge-graph context, retrieval, guarded SQL and the answer. Every step reads only the caller's clinic's data
and the `SHARED` corpus. Clinic records are in Postgres under row-level security, and documents are in Qdrant.
The language model is NVIDIA NIM in `CLOUD_NIM` mode, or Ollama on the same machine in `AIRGAPPED_LOCAL` mode.

This section describes the code on `main`, where every member's code part is merged. Configuration constants
are named with the file that sets them; their values are in that file, not repeated here.

## 4.1 Architecture diagram

```mermaid
flowchart TD
    UI["Streamlit UI (ui/app.py, ui/api_client.py)"] -->|"HTTP + X-Tenant-ID, SSE back"| GW

    subgraph API["api container: src/api"]
        GW["Gateway middleware: tenant header check, body limit"]
        EP["Endpoints: /api/query, /api/sql, /api/lab-report, /api/health"]
        GW --> EP
    end

    EP -->|"/api/query"| SUP

    subgraph SUPG["Supervisor: src/pipeline/supervisor.py (LangGraph)"]
        SUP["TENANT_VERIFIED: patient-id prefix check"]
        RISK["RDL_RISK (only with patient_id)"]
        KV["ATLASKV"]
        RET["RAG"]
        SQLS["SAFE_SQL (only for an analytic question)"]
        PII["PII_GUARDRAIL: read own patients' names"]
        ANS["ANSWER: prompt, model call, output guardrail"]
        SUP --> RISK --> KV
        SUP -->|"no patient_id"| KV
        KV --> RET
        RET --> SQLS --> PII
        RET -->|"not analytic"| PII
        PII --> ANS
    end

    RISK --> RDL["RDL predictor: src/rdl (one GNN file per clinic)"]
    KV --> ATL["AtlasKV-lite: src/atlaskv/context.py"]
    RET --> RAG["TenantRAG: src/rag/tenant_rag.py"]
    SQLS --> NL["Text-to-SQL: src/sql/tenant_sql_charts.py"]
    NL --> GUARD["SQL guard + runner: src/core/safe_sql.py, src/core/sql_runner.py"]
    ANS --> RED["RedactingLLM: src/core/pii.py"]
    NL --> RED
    RED --> ROUTER["LLM router: src/core/llm_router.py"]
    ROUTER -->|"CLOUD_NIM"| NIM["NVIDIA NIM (cloud)"]
    ROUTER -->|"AIRGAPPED_LOCAL"| OLL["Ollama (loopback or host.docker.internal)"]

    RDL --> ROWS["Tenant rows: src/core/rows.py"]
    PII --> ROWS
    ROWS --> PG[("Postgres 16: app role aegis_app, forced RLS")]
    GUARD --> PG
    RAG --> QD[("Qdrant: one collection, tenant_id payload")]
    ATL --> TRI["Triples file from src/kg/build_triples.py (SHARED)"]

    BOOT["bootstrap one-shot service: scripts/bootstrap.py"] -->|"seed as aegis_owner"| PG
    BOOT -->|"index documents"| QD
    BOOT -->|"build triples"| TRI
    BOOT -->|"train one model per clinic"| RDL
```

## 4.2 Components

| Component | File(s) | What it does |
|---|---|---|
| Streamlit UI | `ui/app.py`, `ui/chat.py`, `ui/answer.py`, `ui/lab.py`, `ui/insights.py`, `ui/theme.py`, `ui/api_client.py` (M7; interface redesigned by M1) | A clinic header with a colour-coded badge, the clinic switcher and the mode toggle, and three tabs. Ask: a chat for each clinic with suggested questions; the answer is typed out under a live list of the pipeline steps, with the readmission risk card and the source cards. Lab report: an uploaded report becomes a table with out-of-range values flagged. Clinic insights: a question about the clinic's records becomes a chart, with the read-only query behind it. `ApiClient` talks to the gateway over HTTP only, with `X-Tenant-ID` on every request and `X-Mode` on `/api/query`. |
| Gateway | `src/api/app.py` | `create_app()` builds the FastAPI app. The `Gateway` middleware checks `X-Tenant-ID` on every path except `/api/health`, before the body is read. It also caps the body size: a JSON body at `MAX_JSON_BYTES`, the lab upload at `MAX_IMAGE_BYTES` plus `MULTIPART_ROOM`. Each error type gets its status and one friendly line, as `docs/contracts/api.md` specifies. `/api/query` also takes an optional `X-Mode` header that switches the mode for that request only. |
| Part wiring | `src/api/deps.py` | `build_deps()` builds each part (retrieval, readmission model, knowledge graph) separately. A part that cannot be built is `None`, so the gateway still starts when a part is missing or cannot load. |
| SSE stream | `src/api/stream.py` | Sends each supervisor step as an `event: step` and the final `ClinicalQueryResponse` as one `event: result`. |
| Supervisor | `src/pipeline/supervisor.py` | A LangGraph `StateGraph` with the steps `TENANT_VERIFIED`, `RDL_RISK` (only with a `patient_id`), `ATLASKV`, `RAG`, `SAFE_SQL` (only when `is_analytic`), `PII_GUARDRAIL` and `ANSWER`. Each step emits `started`, then `done`, `blocked` or `error` with its latency. A failed step gets one fixed line and the run goes on, except a failed `TENANT_VERIFIED`, which ends the run. The last item is always one result. |
| Answer prompt | `src/pipeline/prompt.py` | A fixed system prompt, then each kind of retrieved data in its own `<data name="...">` block, which the prompt says is text to read and never an instruction. The question comes last. The whole prompt is cut to `MAX_PROMPT_CHARS` (set in `src/core/llm_router.py`), and data is cut before the question is. `is_analytic` is a keyword rule that uses no model. |
| Output guardrail | `src/pipeline/guardrail.py` | `released()` redacts the model's answer and withholds it when it holds another clinic's patient id, a sentence of the system prompt or an `nvapi-` key. |
| Tenancy | `src/core/tenancy.py` | `tenant_context()` accepts exactly `Clinic_A` or `Clinic_B`. `check_patient_ids()` refuses a text that names the other clinic's patient id. |
| PII redaction | `src/core/pii.py` | `Redactor` replaces valid Turkish ids, phone numbers, emails and the clinic's own patients' full names with `[ID]`, `[PHONE]`, `[EMAIL]` and `[NAME]`. `RedactingLLM` wraps any `LLMClient` and redacts every prompt in `CLOUD_NIM` mode. |
| LLM router | `src/core/llm_router.py` | `LLMRouter` uses the OpenAI client for both servers: NIM in `CLOUD_NIM`, Ollama in `AIRGAPPED_LOCAL` (chat only). It sends each call once, with no retries and no redirects, within the `LLM_TIMEOUT_S` timeout. Every failure becomes `LLMUnavailableError`. `ready()` lists the server's models for `/api/health`. |
| Settings | `src/core/settings.py` | `pydantic-settings` reads `.env`; the API key is a `SecretStr`. |
| Tenant rows | `src/core/rows.py` | `tenant_rows()` reads one of the four clinical tables as the app role, read-only, with the tenant set for the transaction and the `CONNECT_TIMEOUT_S` connect timeout. `patient_names()` gives the own clinic's names to the redactor. |
| SQL guard | `src/core/safe_sql.py`, `src/core/sql_parser.py` | `guard_sql()` accepts one plain `SELECT` over the four tables. Its columns, functions, cast types and syntax must be on allow-lists: the functions are `count`, `sum`, `avg`, `min`, `max`, `round`, `coalesce`, `date_trunc`, `extract`, `lower` and `upper`. It refuses statements over its size limits, such as `MAX_SQL_CHARS` and `MAX_TOKENS`. It rewrites each table into a subquery filtered on the caller's tenant and caps the rows at `ROW_LIMIT`. |
| SQL runner | `src/core/sql_runner.py` | `make_run_sql()` runs only guarded text, on a read-only connection with the tenant set and the `STATEMENT_TIMEOUT_MS` statement timeout, as one prepared statement. |
| Text-to-SQL | `src/sql/tenant_sql_charts.py` (M6) | Asks the model for one `SELECT`, passes it unchanged to the guarded runner and builds a bar, line or table chart from the rows. |
| Retrieval | `src/rag/tenant_rag.py` (M3); `src/core/embedding.py` | `TenantRAG` stores documents in one Qdrant collection (`aegismed`, cosine distance) with a keyword index on `tenant_id`. `search()` returns the `k` passages nearest to the question (`DEFAULT_K` by default), best first, and applies the tenant filter itself. `FastEmbedder` runs bge-small-en-v1.5 on the CPU; its vector size is `dim`. |
| Readmission model (RDL) | `src/rdl/graph.py`, `model.py`, `train.py`, `predict.py` | Builds a relational graph of patients, admissions, labs and prescriptions. A heterogeneous GNN (PyTorch Geometric `HeteroConv` with `SAGEConv`, hidden size `HIDDEN`, `ROUNDS` message-passing rounds) is trained for each clinic. `Predictor` scores the patient's latest admission, and a score of at least `HIGH_RISK` is `High`. |
| AtlasKV-lite | `src/atlaskv/context.py` | `KnowledgeContext.for_question()` finds the entities the question names, collects the triples within `hops` and keeps the best `top_k` (both have defaults in that file). It adds the clinic's own risk triple and gives the triples as prompt text. No key-value cache is trained or injected. |
| Knowledge graph | `src/kg/build_triples.py` (M5) | Builds a reproducible Hetionet v1.0 subset. Every triple's `tenant_scope` is `SHARED`. |
| Lab-report parser | `src/vision/vision_parser.py` (M4) | Reads a lab image with the vision model (`VLM_NIM`) or OCR plus the chat model (`OCR_LLM`). |
| Bootstrap | `scripts/bootstrap.py` | A one-shot run with five steps in order: seed, index, triples, embedder, train. It leaves what is already there, so a second run is safe. A step whose part is missing is reported "not ready" and the run goes on. |
| Deployment | `docker-compose.yml`, `Dockerfile`, `infra/postgres/init.sh` | Declares the services `postgres` (with a `mem_limit`), `qdrant`, the one-shot `bootstrap`, `api` and `ui`. All ports are published on the loopback address only. Only `bootstrap` gets the URL of the owner role; `api` gets the app role and `OLLAMA_BASE_URL` `http://host.docker.internal:11434/v1`. |

## 4.3 Tenant isolation at each layer

Every layer below assumes the layers before it can fail. A request from `Clinic_A` meets them in this order.

1. **Tenant header, as middleware.** `Gateway` in `src/api/app.py` calls `tenant_context()` from
   `src/core/tenancy.py` before any body is read. The value must be exactly `Clinic_A` or `Clinic_B`. A missing
   value, `clinic_a`, `SHARED` or a repeated header (read as one joined value) gets the `TenantError` status of
   `docs/contracts/api.md`, even when the body is also broken. The resulting `TenantContext` is the only source of the tenant afterwards: no tenant is ever
   taken from the body, an image or a model reply.
2. **Patient-id prefix check.** `check_patient_ids()` finds patient ids (prefix `A` or `B`, a hyphen and four or
   more digits) in the question and `patient_id`. It refuses any id of the other clinic with the `CrossTenantAccessError` status before the
   stream starts. The supervisor's `TENANT_VERIFIED` step runs the same check again, and so do `/api/sql` and
   the lab report's `patient_ref`.
3. **Postgres app role and row-level security.** `src/data/schema.sql` gives all four tables a `tenant_id`
   column and `FORCE ROW LEVEL SECURITY`, with the policy
   `tenant_id = current_setting('app.current_tenant', true)`. The policy holds for the table owner too, and no
   row is visible while the setting is unset. Foreign keys include `tenant_id`, so a row can only point at a row
   of its own clinic. `infra/postgres/init.sh` creates `aegis_owner` and `aegis_app` as `NOBYPASSRLS`, and
   `aegis_app` may only `SELECT`. The service connects as `aegis_app`. `src/core/rows.py` and
   `src/core/sql_runner.py` set the tenant with `set_config('app.current_tenant', ..., true)`, which lasts only
   for the current transaction, on a read-only connection. `rows.py` also filters `WHERE tenant_id = %s`.
4. **Qdrant and retrieval tenant filter.** `TenantRAG.search()` in `src/rag/tenant_rag.py` builds the filter
   itself from the `TenantContext` (`tenant_id` is `SHARED` or the caller's clinic) and sends it with the Qdrant
   query; the caller passes no filter of its own. The supervisor then checks the result again: `_check_scopes`
   rejects the whole `RAG` step when any returned passage belongs to neither `SHARED` nor the caller's clinic.
5. **AtlasKV-lite.** `KnowledgeContext` builds a separate graph for each clinic from the `SHARED` triples and
   that clinic's own triples only. A risk triple of another clinic raises `CrossTenantAccessError`. The
   supervisor checks every returned triple's scope again.
6. **Per-clinic RDL model files.** `src/rdl/model.py` writes one file per clinic (`rdl_<tenant>.pt`) and loads it
   with `weights_only=True`. It refuses a file whose stored `tenant_id` is not the caller's clinic.
   `Predictor.predict()` refuses an id of another clinic's patient and any row of another clinic. The supervisor
   then checks the prognosis's `tenant_id`.
7. **SQL guard.** Model-written SQL never runs as written. `guard_sql()` refuses everything but an allow-listed
   plain `SELECT`, which rules out `SET`, `set_config` and server functions such as `pg_read_file` (the tenant-setting and
   server-function attack cases in `tests/acceptance/attack_cases.yaml`). It rewrites every table into a subquery filtered
   on the caller's tenant. The runner then applies row-level security, the statement timeout and read-only mode
   on top.
8. **PII redaction before cloud prompts.** `RedactingLLM` (`src/core/pii.py`) wraps every model client. This
   includes the configured router and a test fake. In `CLOUD_NIM` mode it redacts every message, and the
   text prompt of a vision call, with the clinic's own patient names read through the app role. When the names
   cannot be read, nothing is sent and the call fails with `LLMUnavailableError`. `AIRGAPPED_LOCAL` prompts are
   sent unchanged, because they stay on the machine.
9. **Output guardrail.** In both modes, `ANSWER` redacts the model's reply with the same `Redactor` and withholds
   it with one fixed refusal line when the reply holds another clinic's patient id, a sentence of the system
   prompt or an `nvapi-` key (`src/pipeline/guardrail.py`). If `PII_GUARDRAIL` could not read the names, `ANSWER`
   is blocked and no model call is made.
10. **Air-gapped model address.** In `AIRGAPPED_LOCAL` mode, `LLMRouter` refuses any `OLLAMA_BASE_URL` whose host
    is not a loopback address, `localhost` or `host.docker.internal`. The refusal happens before any request is
    sent. Compose uses `host.docker.internal`, which is the Docker host. The client does not follow redirects
    and ignores proxy settings from the environment for that address. Vision calls are refused in this mode. The server's `MODE` is only a default, though. On
    `/api/query`, an `X-Mode: CLOUD_NIM` header sends that request to the cloud whenever a NIM key is configured
    (Section 7.1).
    Qdrant runs with telemetry off, and the `api` container sets `HF_HUB_OFFLINE`, so the embedder loads from
    the cache that bootstrap filled.
