# HTTP API contract

The FastAPI gateway serves the four endpoints below. Request and response bodies are the JSON form of the
frozen models in `src/core/schemas.py`: field names, field order, types and literal values come from there.
This file and those models are the contract every module, the UI and the tests build against. Change them
only together, and only when the whole team agrees.

## Headers

| Header | Endpoints | Rule |
|---|---|---|
| `X-Tenant-ID` | every endpoint except `GET /api/health` | Required. The value must be exactly `Clinic_A` or `Clinic_B` (case-sensitive). Anything else — missing, `clinic_a`, `Clinic_C`, `SHARED`, `Clinic_A,Clinic_B` — gets `400`. |
| `X-Mode` | `POST /api/query` | Optional. `CLOUD_NIM` or `AIRGAPPED_LOCAL`; any other value gets `422`. Without it the server's configured `MODE` applies. The other endpoints do not read it. |

On the endpoints that need `X-Tenant-ID`, the tenant check runs first, so a request with a bad tenant gets
`400` even when its body is also invalid. Every `tenant_id` typed `TenantID` in a response (the top level,
step events, `prognosis`, `sql`) is the request's `X-Tenant-ID`. A citation's `tenant_id` (typed `Scope`) is
the request's tenant or `SHARED`. None is ever taken from the body, an image or a model reply.

## Errors

Every error response has the body `{"detail": "<one friendly line>"}`. `detail` is always a single string,
for `422` too (never a list or an object). It never contains a stack trace, SQL, raw model output, a secret
or data of another tenant.

| Status | When | Raised in code as |
|---|---|---|
| `400` | `X-Tenant-ID` missing or not exactly `Clinic_A` / `Clinic_B` | `TenantError` |
| `403` | the request names a patient of the other tenant (see Patient ids) | `CrossTenantAccessError` |
| `422` | invalid body, query parameter, `X-Mode` or upload; the SQL guard refuses the generated query; a lab report cannot be read | request validation, `UnsafeSQLError`, `VisionParseError` |
| `503` | the language model is unavailable | `LLMUnavailableError` |
| `500` | any other unexpected failure | any other exception |

### Patient ids

A patient id is a tenant prefix from `TENANT_PREFIX` (`A` for `Clinic_A`, `B` for `Clinic_B`), a hyphen
and four or more digits: `A-0001`, `B-0042`. A patient id whose prefix is not the caller's tenant prefix is
a cross-tenant resource and gets `403`. Protocol document ids such as `B-PROT-01` are not patient ids.

## `GET /api/health`

No headers needed. Response `200`, `application/json`:

```json
{"status": "ok", "mode": "AIRGAPPED_LOCAL", "models_loaded": true}
```

`mode` is the server's configured `MODE` (`CLOUD_NIM` or `AIRGAPPED_LOCAL`). `models_loaded` is `true` when
the models that mode needs are ready to answer, else `false`.

## `POST /api/query`

Request: `application/json`, headers `X-Tenant-ID` (required) and `X-Mode` (optional).

```json
{"question": "Why is patient A-0001 at risk of readmission?", "patient_id": "A-0001"}
```

| Field | Rule |
|---|---|
| `question` | required string, 1 to 2000 characters |
| `patient_id` | optional string; leave the key out when there is none (`null` gets `422`) |

`403` when `patient_id`, or a patient id written in `question`, belongs to the other tenant.

Response `200`, `text/event-stream` (Server-Sent Events):

```text
event: step
data: {"trace_id":"7f3c","tenant_id":"Clinic_A","step":"TENANT_VERIFIED","status":"done","latency_ms":0.4,"mode":"AIRGAPPED_LOCAL","detail":""}

event: step
data: {"trace_id":"7f3c","tenant_id":"Clinic_A","step":"RAG","status":"started","latency_ms":0.0,"mode":"AIRGAPPED_LOCAL","detail":""}

event: result
data: {"trace_id":"7f3c","tenant_id":"Clinic_A","answer":"…","citations":[],"prognosis":null,"triples_used":[],"sql":null,"events":[]}
```

- Each `data:` line holds one JSON object: a `PipelineStepEvent` for `event: step`, a `ClinicalQueryResponse`
  for `event: result`. All events of one request carry the same `trace_id`.
- The stream sends zero or more `step` events in pipeline order, then exactly one `result` event, then ends.
- Lines starting with `:` are keep-alive comments; clients ignore them. Lines may end in CRLF or LF, as the
  Server-Sent Events standard allows.
- A `400`, `403` or `422` is found before the stream starts and is sent as that status with the JSON
  `detail` body instead of a stream; so is a `503` when the model is known to be unavailable before the
  first event.
- Once the stream has started its status is already `200`. A step that fails then is sent as a `step` event
  with `status` `"error"` (or `"blocked"` when a guard stopped it) and a friendly `detail`, and the stream
  still ends with its one `result` event, whose `answer` is a friendly line saying the question could not be
  answered.

## `POST /api/lab-report?method=VLM_NIM|OCR_LLM`

Request: `multipart/form-data`, header `X-Tenant-ID` (required).

| Part | Rule |
|---|---|
| query `method` | required; `VLM_NIM` (vision model) or `OCR_LLM` (OCR, then a language model) |
| form field `file` | required; one PNG or JPEG image, judged by its bytes (file signature), at most 5 MiB (5 × 1024 × 1024 = 5,242,880 bytes) |

Response `200`, `application/json`: a `LabExtractionResult` whose `method` is the requested method.
`403` when the report's `patient_ref` is a patient id of the other tenant. `422` when `method` or `file` is
missing or invalid, or the image cannot be read into a valid result.

## `POST /api/sql`

Request: `application/json`, header `X-Tenant-ID` (required).

```json
{"question": "How many admissions per month in 2026?"}
```

`question` is a required string. Response `200`, `application/json`: a `SQLChartResponse`. `sql_executed` is
the statement that actually ran, after the SQL guard; `rows` hold only the caller's tenant's rows (row-level
security). `422` when the SQL guard refuses the generated statement.

## In-process testing hook

`src/api/app.py` exports `create_app(llm: LLMClient | None = None) -> fastapi.FastAPI`, `LLMClient` being the
interface of `src/core/ports.py`. `None` means the configured model router; tests pass a `FakeLLM` from
`src/core/testing.py` and send requests through `fastapi.testclient.TestClient(create_app(llm=fake))`, then read
`fake.calls`. The module lands with the gateway.
