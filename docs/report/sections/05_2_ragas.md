# Section 5.2 — RAGAS evaluation

<!-- Owner: M3. Outline: "Report section outline" in docs/tasks/M3.md. Every measured number comes from a file in eval/results/; none is typed by hand. -->
<!-- The scores in 5.2.3 are copied from eval/results/ragas_vanilla.json and eval/results/ragas_aegismed.json,
     rounded half-up to 3 decimals; the other-clinic passage counts are copied from the same files as written.
     No difference is written as a number: it is in no result file, so build_report.py would flag it. -->

This section measures what the tenant filter changes in retrieval-augmented answers. Two systems answer the same
30 questions: **Vanilla RAG**, which searches the whole collection, and **AegisMed retrieval**, which searches only
the `SHARED` corpus and the asking clinic's own documents. RAGAS (Es et al., 2024; Section 2.2) scores both on
faithfulness, answer relevancy and context precision.

## 5.2.1 Method

The two systems differ in one thing only: the tenant filter.

| | Vanilla RAG | AegisMed retrieval |
|---|---|---|
| Code | `vanilla_search` in `eval/baselines/vanilla_rag.py` | `TenantRAG.search` in `src/rag/tenant_rag.py` |
| Search | The whole collection, no filter | `tenant_id` is `SHARED` or the asking clinic, as a filter inside the Qdrant query |
| Collection, embedder, k, answer prompt, answer model, judge | Same | Same |

For each question, `eval/run_ragas.py` does the following:

1. It retrieves the passages with the system under test. AegisMed retrieval searches under a `TenantContext` of the
   question's clinic.
2. It has the chat model answer from those passages only.
3. It has RAGAS score the answer: faithfulness against the passages, answer relevancy against the question, and
   context precision of the passages against the question's `ground_truth`.

Each system's three scores are the means over all 30 questions, written to `eval/results/ragas_vanilla.json` and
`eval/results/ragas_aegismed.json`. A question the judge cannot score ends the run with no result file, so every
mean below covers all 30 questions; none is averaged over a subset.

A second pass, `python -m eval.run_ragas --leaks-only`, repeats only the retrieval step for both systems, with no
model call. It counts the retrieved passages that belong to the other clinic (neither `SHARED` nor the asking
clinic), over all 30 questions, and adds that count to each result file as `other_clinic_passages`, keeping the three
scores as the paced run wrote them.

## 5.2.2 Setup

**Questions** (`eval/data/rag_questions.jsonl`). There are 30 questions, 15 asked by each clinic. Each
`ground_truth` is copied word for word from the document that answers the question, never written by hand.

| Kind | Count | Asked by | Answered by | `ground_truth` |
|---|---|---|---|---|
| PubMedQA | 14 (7 per clinic) | `Clinic_A`, `Clinic_B` | A `SHARED` PubMedQA abstract | The record's long answer |
| Own protocol | 12 (6 per clinic) | The clinic that owns the protocol | One of that clinic's six protocols | A sentence of the protocol |
| Overlap | 4 (2 per clinic) | The clinic that owns the protocol | One of that clinic's protocols, on a topic the other clinic's protocols also cover | A sentence of the asking clinic's protocol |

The 12 own-protocol and 4 overlap questions together make the 16 clinic-protocol questions. The PubMedQA questions
are taken from the `pqa_labeled` split (Jin et al., 2019). Both systems may search the `SHARED` corpus, so on these
questions the filter is expected to change little. The protocol questions are where isolation shows: the baseline
can retrieve a protocol of the other clinic, and AegisMed retrieval cannot. The overlap questions are the hardest
case for the baseline, because the other clinic's protocol is on the same topic, so its text is likely to rank high:

| Question | Asked by | Topic | The other clinic's protocol on that topic |
|---|---|---|---|
| q08 | `Clinic_A` | Follow-up after a heart failure admission (A-PROT-04) | B-PROT-01, heart failure titration clinic |
| q09 | `Clinic_A` | Haemoglobin thresholds for an anaemia work-up (A-PROT-05) | B-PROT-02, CKD follow-up, which refers on low haemoglobin |
| q23 | `Clinic_B` | HbA1c and glucose checks in diabetes (B-PROT-04) | A-PROT-02, inpatient hyperglycaemia |
| q24 | `Clinic_B` | The eGFR finding that needs action (B-PROT-02) | A-PROT-06, contrast use when eGFR is low |

**Corpus.** Both systems search one Qdrant collection, `aegismed`, indexed by `scripts/bootstrap.py`. It holds the
first 1,000 PubMedQA `pqa_labeled` records as `SHARED` documents (context plus long answer) and the six synthetic
protocols of each clinic from `generate_protocols` in `src/data/load_ehr_data.py`.

**Retrieval.** The embedder is `BAAI/bge-small-en-v1.5` through fastembed, with 384 dimensions, running on the CPU.
Search uses cosine similarity, and k = 5 passages per question for both systems (`DEFAULT_K` in
`src/rag/tenant_rag.py`).

**Answer model.** `nvidia/nemotron-3.5-super-vl-120b-a12b` on NVIDIA NIM (`CLOUD_NIM` mode) answers with at most
512 tokens. Thinking is off (`NIM_DISABLE_THINKING=true`). The system prompt is the same for both systems:

> You are a clinical assistant. Answer the question using only the numbered passages. If they do not answer it, say
> so. Keep the answer under five sentences.

The passages go in a message of their own, numbered, before the question.

**Judge.** RAGAS 0.4.4 with the same NIM model as judge, through an OpenAI-compatible client:

- JSON mode, with up to 4,096 reply tokens so the judge's verdicts are not cut off, and thinking off.
- A 120-second timeout per request.
- Answer relevancy embeds the judge's generated questions with the same `bge-small-en-v1.5` embedder, on this
  machine.
- Context precision uses the variant that compares against the `ground_truth`.

**Pacing.** A free NIM key is rate-limited per minute, so the run is sequential. It first answers the 30
questions one at a time, then judges them one at a time. Each request to the judge is retried up to six times by the
client. If a question's answer or scoring still fails, that question is tried again up to six times, waiting 30 s,
60 s, 90 s and so on between tries, until the rate limit resets. A question that fails every try ends the run.

## 5.2.3 Results

From `eval/results/ragas_vanilla.json` and `eval/results/ragas_aegismed.json`. The three RAGAS scores are means over
the 30 questions, from 0 to 1, higher is better. The last row is a count over all 30 questions, lower is better.

| Metric | Vanilla RAG | AegisMed retrieval |
|---|---|---|
| Faithfulness | 0.964 | 0.961 |
| Answer relevancy | 0.795 | 0.833 |
| Context precision | 0.953 | 0.939 |
| Retrieved passages of the other clinic (`other_clinic_passages`) | 4 | 0 |

## 5.2.4 What the difference means

Read the scores with Section 2.2 in mind: RAGAS measures whether the answer is grounded and relevant, not whether
a passage was allowed to be retrieved. A passage of the other clinic can raise faithfulness and context precision
for the baseline, because it may well answer the question.

The RAGAS scores of the two systems are close, and the filter does not make AegisMed retrieval better on all three.
Vanilla RAG is slightly higher on faithfulness and context precision, and AegisMed retrieval is higher on answer
relevancy. With 30 questions, one run and a non-deterministic judge (Section 5.2.5), none of these gaps is shown to
be more than noise. The result files hold only the means, so the reasons below are what each metric allows, not a
per-question finding.

**Faithfulness** (Vanilla 0.964, AegisMed 0.961). The two scores are almost equal. Both systems tell the model to
answer only from the passages it was given, and faithfulness checks the answer against those passages, whichever
they are. A passage of the other clinic is still a passage the answer may rely on, so retrieving one does not by
itself lower faithfulness. The scores show that the filter neither helped nor hurt grounding in a way this set can
detect.

**Answer relevancy** (Vanilla 0.795, AegisMed 0.833). AegisMed retrieval scores higher here. This metric scores the
answer against the question only and is 0 for a question whose answer the judge marks noncommittal (Section 2.2),
so it moves with how often the model answers directly. The files cannot show which questions caused the gap, and
with 30 questions it may come from a few answers or from judge variance; it is not evidence that the filter makes
answers more relevant.

**Context precision** (Vanilla 0.953, AegisMed 0.939). Vanilla RAG is slightly higher, the opposite of the drop
expected from its leaked passages. Two things in the metric explain why leaks need not lower it. First, the leaks are
few: the baseline retrieved 4 passages of the other clinic over the 30 questions, so most of its top-5 lists equal
AegisMed retrieval's. Second, context precision asks whether each passage is useful for reaching the
`ground_truth`, not whether it was allowed. On an overlap question the other clinic's protocol is on the same topic
and can be judged useful. Where the filter removes such a passage, the next passage that takes its place may be judged
less useful, which can lower AegisMed retrieval's precision instead.

**Isolation is not measured by these scores.** What keeps one clinic's protocols out of the other clinic's answers
is the filter inside the query. The acceptance tests (`tests/acceptance/test_m3_rag.py`) check it directly. A
search with the exact text of the other clinic's protocol never returns it. Exactly k passages come back even when
the other clinic's documents match best. The baseline, run on the same index, does return the other clinic's
documents. The RAGAS comparison shows what the filter costs or gains in answer quality. The tests show that the
filter holds.

The isolation result of this run is the last row of the table. Over the same 30 questions, Vanilla RAG retrieved 4
passages that belong to the other clinic, and AegisMed retrieval retrieved 0. Each of those 4 passages was put in
front of the answer model for a clinic that may not see it; with the filter, none was. This is the difference the
tenant filter is built for, and RAGAS does not show it: a leaked passage can be faithful to, relevant to and useful
for the question, so it can leave all three scores unchanged or even raise them.

## 5.2.5 Limitations

- **LLM judge.** One model writes every answer and judges it. Self-preference and the other judge biases of
  Section 2.2 can move every score. The scores compare the two systems under one judge; they are not an absolute
  measure of answer quality and cannot be compared with scores from other papers or another judge.
- **30 questions.** Each mean rests on 30 answers, so a few questions can move it. No confidence interval is
  reported, and a small difference between the systems may be noise.
- **Synthetic protocols.** The 12 protocols are short synthetic paragraphs, one per topic. Real clinic protocols are
  longer, overlap more and change over time, so retrieval on them could be harder for both systems.
- **Only the means and one count are stored.** The result files hold the mean of each metric and the total
  other-clinic passage count per system, so this section cannot separate the PubMedQA questions from the protocol
  and overlap questions, or say which questions the 4 leaked passages came from.
- **One run.** The answer model and the judge are not deterministic, so a rerun can give slightly different scores.

## References for this section

- Es, S., James, J., Espinosa-Anke, L., & Schockaert, S. (2024). RAGAS: Automated Evaluation of Retrieval
  Augmented Generation. In *Proceedings of the 18th Conference of the European Chapter of the Association for
  Computational Linguistics: System Demonstrations (EACL 2024)*, pp. 150–158.
  https://aclanthology.org/2024.eacl-demo.16/ (arXiv:2309.15217)
- Jin, Q., Dhingra, B., Liu, Z., Cohen, W. W., & Lu, X. (2019). PubMedQA: A Dataset for Biomedical Research
  Question Answering. In *Proceedings of EMNLP-IJCNLP 2019*. arXiv:1909.06146. https://arxiv.org/abs/1909.06146
