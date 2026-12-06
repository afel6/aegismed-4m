# Section 6 — Gain and value

<!-- Owner: M6. Outline: "Report section outline" in docs/tasks/M6.md. Every measured number comes from a file in eval/results/; none is typed by hand. -->

This section states what AegisMed gains over the simpler alternative for each measured part, and what each
mode costs to run. Every gain is a formula over two measured results. The RAGAS gains are computed by
`eval/run_gain_value.py` and stored in
[`eval/results/gain_value.json`](https://github.com/afel6/aegismed-4m/blob/main/eval/results/gain_value.json); no result below is computed by hand.

## 6.1 Answer quality: tenant-filtered retrieval against vanilla RAG

`eval/run_ragas.py` scores two retrieval set-ups on the same questions. Both share the Qdrant collection, the
embedder, the number of passages retrieved and the answer prompt; only the tenant filter differs. The AegisMed
set-up retrieves only the asking clinic's passages and the `SHARED` corpus; the vanilla set-up has no filter.
The question set (`eval/data/rag_questions.jsonl`) mixes PubMedQA questions from the shared corpus with
questions answered by one clinic's own protocols, some of them on topics both clinics' protocols cover. The NIM
chat model writes every answer and judges it (Section 5.2). This compares retrieval only, not the whole gateway
and supervisor.

For each of the three RAGAS scores, the gain is the relative change of AegisMed retrieval over vanilla RAG:

`relative change = (AegisMed − Vanilla) / Vanilla`

The inputs are the scores in [`eval/results/ragas_vanilla.json`](https://github.com/afel6/aegismed-4m/blob/main/eval/results/ragas_vanilla.json) and
[`eval/results/ragas_aegismed.json`](https://github.com/afel6/aegismed-4m/blob/main/eval/results/ragas_aegismed.json); the result is the key
`ragas_<metric>_relative_change` of `gain_value.json`. The table gives the scores rounded half up to three
decimals, as Section 5.2 does; the relative change is computed from the unrounded scores and rounded the
same way, to three decimal places.

| Metric | Vanilla | AegisMed | Relative change |
|---|---:|---:|---:|
| Faithfulness | 0.964 | 0.961 | −0.003 |
| Answer relevancy | 0.795 | 0.833 | 0.048 |
| Context precision | 0.953 | 0.939 | −0.015 |

**Answer relevancy rose; faithfulness and context precision fell slightly.** The relative changes are negative for
faithfulness and context precision and positive for answer relevancy. No run isolated the cause of these
differences, and on one run over a small question set none of them is shown to be more than noise (Section 5.2).

**Passages from the other clinic.** The same files also count, over all questions, the retrieved passages that
belong to the other clinic (key `other_clinic_passages`, written by the retrieval-only `--leaks-only` option of
`eval/run_ragas.py`). Vanilla RAG retrieved 4 such passages
([`ragas_vanilla.json`](https://github.com/afel6/aegismed-4m/blob/main/eval/results/ragas_vanilla.json)); AegisMed retrieval retrieved 0
([`ragas_aegismed.json`](https://github.com/afel6/aegismed-4m/blob/main/eval/results/ragas_aegismed.json)). This count measures the property the tenant
filter exists for, that one clinic's data never reaches the other clinic's answers; the three RAGAS scores do
not. The count is reported as measured: `eval/run_gain_value.py` computes relative changes for the three RAGAS
scores only, so `gain_value.json` holds none for it. Section 6.2 gives the attack results for the same property.

## 6.2 Results the gain rests on

**Tenant isolation.** Every attack case of `tests/acceptance/attack_cases.yaml` passed in the run recorded in
[`eval/results/security_junit.xml`](https://github.com/afel6/aegismed-4m/blob/main/eval/results/security_junit.xml): no test failed, errored or was
skipped. `docs/security_audit.md` lists each attack with its result, and Section 7 states the limits of that run
(an in-memory Qdrant and the repo's `HashEmbedder`).

**Readmission model against its flat-feature baseline.** The graph model brings no gain on this data. On the same
patient split ([`readmission_flat.json`](https://github.com/afel6/aegismed-4m/blob/main/eval/results/readmission_flat.json),
[`rdl_graph.json`](https://github.com/afel6/aegismed-4m/blob/main/eval/results/rdl_graph.json), Section 5.6):

| Clinic | Flat AUROC | Graph AUROC | Flat F1 | Graph F1 | All-positive F1 |
|---|---:|---:|---:|---:|---:|
| Clinic_A | 0.772 | 0.626 | 0.36 | 0.154 | 0.199 |
| Clinic_B | 0.612 | 0.542 | 0.326 | 0.281 | 0.302 |

The flat logistic regression is higher on AUROC and F1 in both clinics, and the graph model's F1 is below the
all-positive F1 in both. For this synthetic task, the simpler baseline is the better choice.

**Latency, measured in `CLOUD_NIM` mode only.** Two benchmarks timed real model calls:

| Benchmark | Simpler path | Mean latency | Heavier path | Mean latency | Source |
|---|---|---:|---|---:|---|
| Knowledge-graph context | AtlasKV-lite pruned triples | 1,054.8 ms | every triple within the hop limit | 1,852.6 ms | `atlaskv_cloud.json` |
| Lab-report parsing | `OCR_LLM` | 3,047.1 ms | `VLM_NIM` | 16,980.0 ms | `vision_accuracy.json` |

The pruned knowledge block sent 1,384.6 characters to the model on average against 6,795.5 for the full block,
which the prompt builder had already cut to `MAX_PROMPT_CHARS`. Both lab-report methods read all 114 fields
correctly, so the faster `OCR_LLM` path cost no accuracy on these images. No result file records an
`AIRGAPPED_LOCAL` run, so latency in that mode is not measured (Section 7).

**SQL execution accuracy.** In `CLOUD_NIM` mode the model's query returned the same rows as the gold query for
every question of the set: execution accuracy 1.0 over 20 questions
([`sql_accuracy.json`](https://github.com/afel6/aegismed-4m/blob/main/eval/results/sql_accuracy.json), Section 5.5). No simpler text-to-SQL path was
measured against it, so this is a result the gain rests on, not a gain: the guard refused none of the model's
queries, so its checks cost no accuracy on this set.

## 6.3 Cost per mode

- **`AIRGAPPED_LOCAL`** runs the chat model with Ollama on the team's own machine, with no per-request charge;
  its cost is that machine and its power, which no run measured. It has no vision model, so lab reports go
  through `OCR_LLM` only. It stays off the cloud only while no NVIDIA NIM key is set: a request with the
  `X-Mode: CLOUD_NIM` header goes to the cloud whenever a key is set (Section 7).
- **`CLOUD_NIM`** calls NVIDIA NIM with each member's free key from https://build.nvidia.com (README). Free use is
  limited by NVIDIA's credits and rate limits; no result file records credits used or a charge.

No published price or clinician time is used in this section: none was measured, and none was agreed with M1 as an
assumption.

## 6.4 Value

On these synthetic data, every attack test passed, and tenant-filtered retrieval returned no passage of the
other clinic where vanilla RAG returned some. Against vanilla RAG it scored higher on answer relevancy and
slightly lower on faithfulness and context precision. The lighter
choices, pruned knowledge-graph context and the `OCR_LLM` lab path, were faster than the heavier ones with no
accuracy loss measured, and the flat readmission model beat the graph model. These are results of small synthetic
test sets in one cloud mode; they show how the design behaves as built, not its clinical value.
