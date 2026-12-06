# Section 6 — Gain and value

<!-- Owner: M6. Outline: "Report section outline" in docs/tasks/M6.md. Every measured number comes from a file in eval/results/; none is typed by hand. -->

This section states in numbers what AegisMed gains for its user, the clinician of one clinic, and how each figure
was calculated. Every gain below is a formula over measured results: `eval/run_gain_value.py` computes it from the
result files of Section 5 and stores it, with its formula and its source files, in
[`eval/results/gain_value.json`](https://github.com/afel6/aegismed-4m/blob/main/eval/results/gain_value.json); no gain
is computed by hand. Every result that involves a language model comes from a `CLOUD_NIM` run; no `AIRGAPPED_LOCAL`
run was measured. The readmission, knowledge-graph statistics and attack-test results use no language model.

## 6.1 Gains for the clinician

Each row names the key of `gain_value.json` that holds the figure. The formulas use the field names stored beside
the figures in that file; ms is milliseconds.

| Gain for the clinician | Result | How it was calculated | Source |
|---|---|---|---|
| Other clinics' records kept out of the answer | Vanilla RAG retrieved 4 passages of the other clinic over the 30 questions; AegisMed retrieval retrieved 0. That is 4 passages removed, 100% of them. | `removed = vanilla − aegismed`; `removed_fraction = removed / vanilla`. The counts are the key `other_clinic_passages` of the two RAGAS result files; the questions are the lines of `eval/data/rag_questions.jsonl`. | `ragas_vanilla.json`, `ragas_aegismed.json`; key `user_gains.other_clinic_passages` |
| Time to read one lab report | 13,932.9 ms less per report (13.9 s, 82.1% less): 3,047.1 ms with `OCR_LLM` against 16,980.0 ms with `VLM_NIM`, at equal accuracy, as both methods read all 114 fields of the 10 reports correctly. | `saved_ms = vlm_nim_mean_ms − ocr_llm_mean_ms`; `saved_s = saved_ms / MS_PER_S`; `saved_fraction = saved_ms / vlm_nim_mean_ms`. Each mean is the latency of one parse call, averaged over the 10 report images. | `vision_accuracy.json`; key `user_gains.lab_report_reading_time` |
| Manual entries removed | 11.4 fields per lab report on average (the patient reference, the date, and each biomarker's value and unit) are read into the table automatically, so the clinician does not type them: 114 correct fields over 10 reports. | `per_report = fields_correct / reports`, from the `OCR_LLM` results. | `vision_accuracy.json`; key `user_gains.fields_read_per_report` |
| Shorter prompt and faster answer with knowledge-graph context | 5,411.0 fewer prompt characters per question (79.6% fewer): 1,384.6 with the pruned triples against 6,795.5 with every triple within the hop limit. 797.8 ms less model latency per question (43.1% less): 1,054.8 ms against 1,852.6 ms. Both over 20 questions. | `chars_saved = full_sent_chars_mean − pruned_sent_chars_mean`; `latency_saved_ms = full_latency_ms_mean − pruned_latency_ms_mean`; each fraction divides the saving by the full value. The full block is the one the prompt builder had already cut to `MAX_PROMPT_CHARS`. | `atlaskv_cloud.json`; key `user_gains.kg_context` |
| Questions answered from the clinic's records without writing SQL | 20 of 20 questions: for each, the model's query returned the same rows as the gold query (execution accuracy 1.0), from a question typed in words. | `answered_correctly = execution_accuracy × questions`, rounded to a whole number. | `sql_accuracy.json`; key `user_gains.sql_without_writing_sql` |

These figures come from small synthetic test sets in one cloud mode. The lab-report time is the time of the model
call, not a clinician's time, and the manual-entry figure counts fields, not minutes: Section 6.4 says what was not
measured.

## 6.2 Answer quality: tenant-filtered retrieval against vanilla RAG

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

**Answer relevancy rose; faithfulness and context precision fell slightly.** No run isolated the cause of these
differences, and on one run over a small question set none of them is shown to be more than noise (Section 5.2).
The three RAGAS scores do not measure the property the tenant filter exists for, that one clinic's data never
reaches the other clinic's answers; the count of the other clinic's passages in Section 6.1 does.

## 6.3 Results the gains rest on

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
all-positive F1 in both. For this synthetic task, the simpler baseline is the better choice (Section 3.4 says why
the application still serves the graph model, and Section 7.3 lists the switch as future work).

**SQL execution accuracy.** No simpler text-to-SQL path was measured against the guarded one, so the SQL figure of
Section 6.1 is a gain over writing SQL by hand, not over another model: the guard refused none of the model's
queries, so its checks cost no accuracy on this set ([`sql_accuracy.json`](https://github.com/afel6/aegismed-4m/blob/main/eval/results/sql_accuracy.json),
Section 5.5).

## 6.4 Cost and clinician time: not measured

- **Cost per query was not measured.** In `CLOUD_NIM` mode every run used the members' free NVIDIA NIM keys from
  https://build.nvidia.com (README). Free use is limited by NVIDIA's credits and rate limits, and no result file
  records credits used or a charge, so no cost per query is given. `AIRGAPPED_LOCAL` runs the chat model with
  Ollama on the team's own machine with no per-request charge; its cost is that machine and its power, which no run
  measured. It stays off the cloud only while no NVIDIA NIM key is set: a request with the `X-Mode: CLOUD_NIM`
  header goes to the cloud whenever a key is set (Section 7).
- **Clinician time was not measured.** No run timed a clinician reading a lab report, typing its fields or writing
  a SQL query, so Section 6.1 gives model latencies and counts, not minutes saved in a clinician's day.

No published price and no assumed baseline of clinician time is used in this section.

## 6.5 The success conditions of Section 1.4

Section 1.4 set three conditions for success. Measured against the result files, two are met and one is not met as
worded:

| Condition (Section 1.4) | Verdict | Evidence |
|---|---|---|
| Isolation holds: every prepared cross-clinic attack case is blocked | Met | Every attack test passed, with none failed, errored or skipped (`security_junit.xml`, Section 6.3); retrieval returned 0 passages of the other clinic (Section 6.1). |
| Answers are well grounded: tenant-aware retrieval performs at least as well as a plain RAG baseline on the RAGAS metrics | Not met as worded | AegisMed retrieval scored higher on answer relevancy (0.833 against 0.795) but lower on faithfulness (0.961 against 0.964) and context precision (0.939 against 0.953) (`ragas_aegismed.json`, `ragas_vanilla.json`). None of the three differences is shown to be more than noise of one run over 30 questions (Section 5.2), so the results show neither a gain nor a loss in grounding. |
| The data tools are accurate: correct SQL results on the prepared questions, and lab reports read correctly | Met | Execution accuracy 1.0 over 20 questions (`sql_accuracy.json`); 114 of 114 fields read correctly by both lab-report methods (`vision_accuracy.json`). |
