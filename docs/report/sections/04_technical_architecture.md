# Section 4 — Technical architecture

<!-- Owner: M1. Every measured number comes from a file in eval/results/; none is typed by hand. -->

The system is one FastAPI gateway that answers a clinician of one clinic at a time (`Clinic_A` or `Clinic_B`).
A LangGraph supervisor runs each question through a fixed chain of steps: readmission risk, AtlasKV-inspired
knowledge-graph context, retrieval, guarded SQL and the answer. Every step reads only the caller's clinic's data
and the `SHARED` corpus. Clinic records are in Postgres under row-level security, and documents are in Qdrant.
The language model is `nvidia/nemotron-3.5-super-vl-120b-a12b` on NVIDIA NIM in `CLOUD_NIM` mode, or
`qwen2.5:3b` in Ollama on the host machine in `AIRGAPPED_LOCAL` mode. Besides `/api/query`, the gateway serves
`/api/sql` (a clinic question to a chart) and `/api/lab-report` (a lab image to a table of values), and
`/api/health`.

This section describes the code on `main`, where every member's code part is merged. Configuration constants
are named with the file that sets them; their values are in that file, not repeated here.

## 4.1 Architecture diagrams

The architecture is drawn in three figures, so that every label stays readable in print. Each frame is a place
where code runs or data is kept: the clinician's browser, a Docker container (`ui`, `api`, `postgres`, `qdrant` and
the one-shot `bootstrap`, all in `docker-compose.yml`), a Docker volume, the repository and the image built from it,
the host machine outside Docker, where Ollama runs, NVIDIA's cloud, and the sites the first run downloads from. Every part inside the `api` container runs on the CPU.

#### Figure A — The question path (`/api/query`)

```mermaid
flowchart TD
    %%{init: {"flowchart": {"nodeSpacing": 15, "rankSpacing": 24, "padding": 6, "wrappingWidth": 180}}}%%
    subgraph BR["Browser"]
        USER["Clinician"]
    end
    subgraph UIC["ui container"]
        UI["Streamlit UI"]
    end
    subgraph APIC["api container, CPU only"]
        GW["FastAPI gateway: tenant header check"]
        SUP["LangGraph supervisor: TENANT_VERIFIED"]
        GNN["RDL_RISK: readmission GNN, PyTorch FP32"]
        KV["ATLASKV: knowledge triples as prompt text"]
        RAG["RAG: tenant-filtered search; embedder bge-small-en-v1.5, ONNX FP16"]
        SQL["SAFE_SQL: text-to-SQL, SQL guard, runner"]
        ANS["PII_GUARDRAIL, ANSWER, output guardrail"]
        LLM["LLM router; PII redaction of text prompts in CLOUD_NIM"]
    end
    subgraph PGC["postgres container"]
        PG[("Postgres: row-level security")]
    end
    subgraph QDC["qdrant container"]
        QD[("Qdrant: one collection, tenant_id")]
    end
    subgraph HOST["Host machine, outside Docker"]
        OLL["Ollama: qwen2.5:3b, open-weight, Q4_K_M"]
    end
    subgraph CLOUD["NVIDIA NIM cloud API"]
        NIM["nemotron-3.5-super-vl-120b-a12b, open-weight, precision not published"]
    end

    USER --> UI
    UI -->|"HTTP + X-Tenant-ID, SSE back"| GW
    GW -->|"/api/query"| SUP
    SUP -->|"with patient_id"| GNN
    SUP -->|"no patient_id"| KV
    GNN --> KV
    KV --> RAG
    RAG -->|"analytic question"| SQL
    RAG -->|"other questions"| ANS
    SQL --> ANS
    SQL -->|"question"| LLM
    ANS -->|"answer prompt"| LLM
    RAG --> QD
    GNN -->|"tenant rows"| PG
    SQL -->|"guarded SELECT"| PG
    ANS -->|"own patients' names"| PG
    LLM -->|"CLOUD_NIM"| NIM
    LLM -->|"AIRGAPPED_LOCAL"| OLL
```

The `/api/query` path runs the supervisor's steps in order; `RDL_RISK` runs only for a question about one patient,
and `SAFE_SQL` only for an analytic question. Retrieval embeds the question with `bge-small-en-v1.5` inside the
`api` container and searches Qdrant with the clinic's filter. Every model call goes through the LLM router, which
redacts the text of each prompt in `CLOUD_NIM` mode before it leaves the machine.

#### Figure B — The lab-report and SQL paths (`/api/lab-report`, `/api/sql`)

```mermaid
flowchart TD
    %%{init: {"flowchart": {"nodeSpacing": 15, "rankSpacing": 40, "padding": 6, "wrappingWidth": 180}}}%%
    subgraph UIC["ui container"]
        UI["Streamlit UI"]
    end
    subgraph APIC["api container, CPU only"]
        GW["FastAPI gateway: tenant header check"]
        VIS["Lab-report parser"]
        OCR["RapidOCR PP-OCRv4, ONNX FP32"]
        SQL["Text-to-SQL, SQL guard, runner"]
        LLM["LLM router; PII redaction of text prompts in CLOUD_NIM"]
    end
    subgraph PGC["postgres container"]
        PG[("Postgres: row-level security")]
    end
    subgraph HOST["Host machine, outside Docker"]
        OLL["Ollama: qwen2.5:3b, open-weight, Q4_K_M"]
    end
    subgraph CLOUD["NVIDIA NIM cloud API"]
        NIM["nemotron-3.5-super-vl-120b-a12b, open-weight, precision not published"]
    end

    UI -->|"HTTP + X-Tenant-ID"| GW
    GW -->|"/api/lab-report"| VIS
    GW -->|"/api/sql"| SQL
    VIS -->|"VLM_NIM: image, sent as it is"| LLM
    VIS -->|"OCR_LLM"| OCR
    OCR -->|"text"| LLM
    SQL -->|"question"| LLM
    SQL -->|"guarded SELECT"| PG
    LLM -->|"CLOUD_NIM"| NIM
    LLM -->|"AIRGAPPED_LOCAL, chat only"| OLL
```

The gateway calls these two parts directly, without the supervisor. `/api/sql` uses the same text-to-SQL part as
`SAFE_SQL`. `/api/lab-report` reads a lab image with the vision model (`VLM_NIM`), which receives the image as it
is, or with RapidOCR and the chat model (`OCR_LLM`), which receives the text RapidOCR read. Ollama has no vision
model, so `AIRGAPPED_LOCAL` serves chat only.

#### Figure C — Bootstrap, data stores and first-run downloads

```mermaid
flowchart TD
    %%{init: {"flowchart": {"nodeSpacing": 15, "rankSpacing": 40, "padding": 6, "wrappingWidth": 150}}}%%
    subgraph EXT["External downloads, first run only"]
        HF["Hugging Face Hub: PubMedQA, bge-small-en-v1.5"]
        GH["GitHub: Hetionet v1.0"]
    end
    subgraph BOOTC["bootstrap container, one-shot"]
        BOOT["Bootstrap: seed, index, triples, embedder, train"]
    end
    subgraph REPO["Repository and image"]
        TRI[("data/med_triples.parquet")]
    end
    subgraph PGC["postgres container"]
        PG[("Postgres: row-level security")]
    end
    subgraph QDC["qdrant container"]
        QD[("Qdrant: one collection, tenant_id")]
    end
    subgraph VOLC["Docker volumes"]
        MOD[("models: one readmission model file per clinic")]
        CACHE[("model_cache: embedder files")]
    end
    subgraph APIC["api container, CPU only"]
        GNN["RDL_RISK"]
        KV["ATLASKV"]
        RAG["RAG and its embedder, offline"]
    end

    HF --> BOOT
    GH -->|"if the triples file is missing"| BOOT
    BOOT -->|"seed"| PG
    BOOT -->|"index"| QD
    BOOT -->|"triples, if missing"| TRI
    BOOT -->|"train"| MOD
    BOOT -->|"embedder"| CACHE
    TRI --> KV
    MOD --> GNN
    CACHE --> RAG
```

The one-shot bootstrap run fills Postgres and Qdrant, trains one readmission model file per clinic into the
`models` volume, which the `api` container mounts read-only, and downloads the embedder into the `model_cache`
volume, which the `api` container reads with Hugging Face downloads switched off. The triples file
`data/med_triples.parquet` is already in the repository and the image; the bootstrap run builds it from Hetionet
only when it is missing. The downloads happen on the first run only: PubMedQA and the embedder from the
Hugging Face Hub, and Hetionet from GitHub when the triples file has to be built. Section 4.2 names the file of
each part.

### 4.1.1 Models and where they run

| Model | Provider or open-source | Precision | Where it runs | Used for |
|---|---|---|---|---|
| `nvidia/nemotron-3.5-super-vl-120b-a12b` | Open-weight NVIDIA model (OpenMDW licence), called through NVIDIA's hosted NIM API, a commercial service | Not published in the sources checked: NVIDIA's NIM model card on NGC lists BF16 and NVFP4 weights and does not say which one the hosted API serves | NVIDIA cloud (`integrate.api.nvidia.com`), called from the `api` container | `CLOUD_NIM`: answers, text-to-SQL, the chat step of `OCR_LLM`, and the image in `VLM_NIM` |
| `qwen2.5:3b` | Open-weight Qwen model, from the Ollama library | Q4_K_M: the default `qwen2.5:3b` tag is the same file as `qwen2.5:3b-instruct-q4_K_M` (Ollama library page) | Ollama on the host machine, reached from the `api` container at `host.docker.internal` | `AIRGAPPED_LOCAL`: answers, text-to-SQL and the chat step of `OCR_LLM`; no vision |
| `BAAI/bge-small-en-v1.5`, through fastembed | Open-source (MIT licence); fastembed loads `model_optimized.onnx` of the Hugging Face repository `Qdrant/bge-small-en-v1.5-onnx-Q` | FP16: the repository's card calls the port quantized, but every weight tensor stored in that file is float16, and its `ort_config.json` sets `fp16` with no quantization | CPU, ONNX Runtime: the `api` container for questions, the `bootstrap` container for indexing | Embedding questions and documents for Qdrant |
| `ReadmissionGNN` (`src/rdl/model.py`) | Built and trained by the team with PyTorch and PyTorch Geometric | FP32: PyTorch's default; no half-precision or quantization call in `src/rdl/` | CPU: trained by the `bootstrap` container, one file per clinic, loaded by the `api` container | Readmission risk in `RDL_RISK` |
| RapidOCR models: PP-OCRv4 text detection and recognition, and the PP-OCR mobile text-direction classifier | Open-source PaddleOCR models in ONNX, shipped inside the `rapidocr-onnxruntime` package | FP32: the weights of all three ONNX files are float32, with no quantized operators | CPU, ONNX Runtime, in the `api` container | Reading the text of a lab image in `OCR_LLM` |

Sources for the precision column: the NGC model card of
[nemotron-3.5-super-vl-120b-a12b](https://catalog.ngc.nvidia.com/orgs/nim/nvidia/models/nemotron-3.5-super-vl-120b-a12b/-/model-card)
and its [Hugging Face card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16) (open
weights, licence); the Ollama library page of [qwen2.5:3b](https://ollama.com/library/qwen2.5:3b); for the
embedder and RapidOCR, the weight types stored in the ONNX files themselves (the embedder's file as fastembed's
model list names it, and the files inside the installed `rapidocr-onnxruntime` package); for the graph model,
the code in `src/rdl/`.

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
| Text-to-SQL | `src/sql/tenant_sql_charts.py` (M6) | Serves `/api/sql` and the supervisor's `SAFE_SQL` step. Asks the model for one `SELECT`, takes the statement out of a code fence when the reply has one, passes it otherwise unchanged to the guarded runner and builds a bar, line or table chart from the rows. |
| Retrieval | `src/rag/tenant_rag.py` (M3); `src/core/embedding.py` | `TenantRAG` stores documents in one Qdrant collection (`aegismed`, cosine distance) with a keyword index on `tenant_id`. `search()` returns the `k` passages nearest to the question (`DEFAULT_K` by default), best first, and applies the tenant filter itself. `FastEmbedder` runs bge-small-en-v1.5 on the CPU; its vector size is `dim`. |
| Readmission model (RDL) | `src/rdl/graph.py`, `model.py`, `train.py`, `predict.py` | Builds a relational graph of patients, admissions, labs and prescriptions. A heterogeneous GNN (PyTorch Geometric `HeteroConv` with `SAGEConv`, hidden size `HIDDEN`, `ROUNDS` message-passing rounds) is trained for each clinic. `Predictor` scores the patient's latest admission, and a score of at least `HIGH_RISK` is `High`. |
| AtlasKV-lite | `src/atlaskv/context.py` | `KnowledgeContext.for_question()` finds the entities the question names, collects the triples within `hops` and keeps the best `top_k` (both have defaults in that file). It adds the clinic's own risk triple and gives the triples as prompt text. No key-value cache is trained or injected. |
| Knowledge graph | `src/kg/build_triples.py` (M5) | Builds a reproducible Hetionet v1.0 subset. Every triple's `tenant_scope` is `SHARED`. |
| Lab-report parser | `src/vision/vision_parser.py` (M4) | Serves `/api/lab-report`. The request's `method` chooses how a lab image is read: with the vision model (`VLM_NIM`, refused in `AIRGAPPED_LOCAL`) or with RapidOCR on the CPU plus the chat model (`OCR_LLM`). The flags are computed in code from the reference ranges. |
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
