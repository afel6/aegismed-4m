# Section 3 — Alternative methods

<!-- Owner: M4. Outline: "Report section outline" in docs/tasks/M4.md. Every measured number comes from a file in eval/results/; none is typed by hand. -->

For each main part of AegisMed-4M the team weighed more than one method. This section lists the alternatives
and their trade-offs, which were built and measured, and why the team chose the one it did. Three of them were
built and measured against each other on the team's own test data: retrieval with and without the tenant filter
(Section 5.2), a flat-feature model against the graph model for readmission risk (Section 5.6), and two ways of
reading a lab report (Section 5.3).

## 3.1 Deployment: where the language models run

The first choice was where the models run, because it decides cost, privacy and what can be measured. The team
weighed three approaches (design spec, section 6).

| Approach | How it works | Trade-off | Decision |
|---|---|---|---|
| **Hybrid** | NVIDIA NIM in the cloud for chat and vision (`CLOUD_NIM`); Ollama with a small 4-bit model on the laptop for air-gapped use (`AIRGAPPED_LOCAL`) | Needs a NIM key, and every claim stays real and measurable in both modes | **Chosen** |
| All local | Every model runs in Ollama on the laptop's GTX 1650 (4 GB) | A real air gap, but weaker answers, slow vision on 4 GB and no useful VRAM result | Not chosen |
| All cloud | Every model call goes to NIM | Simplest, but no Cloud/Air-gapped switch, every query costs cloud calls, and no VRAM result | Not chosen |

One OpenAI-compatible client serves both modes, so the switch is a change of server address
(`src/core/llm_router.py`). The cloud models changed during the project: NVIDIA retired the first two
(`meta/llama-3.3-70b-instruct` for chat and `meta/llama-3.2-11b-vision-instruct` for vision, which now answer
HTTP 410 Gone), so both roles moved to `nvidia/nemotron-3.5-super-vl-120b-a12b`. Because the client is
OpenAI-compatible, that was a change of model name in the settings, not of code.

The hybrid choice has one gap that matters for this report: Ollama has no vision model
in this project, so in `AIRGAPPED_LOCAL` mode a lab report can be read only by OCR and the chat model
(Section 7).

## 3.2 Alternatives table

| Part | Alternative | Trade-off | Built and measured? |
|---|---|---|---|
| Retrieval | **AegisMed retrieval**: Qdrant search filtered to the caller's clinic and the `SHARED` corpus | Never returns the other clinic's documents; the filter must be applied on every search | Yes, Section 5.2 |
| Retrieval | **Vanilla RAG** (Lewis et al., 2020): the same collection searched with no tenant filter (`eval/baselines/vanilla_rag.py`) | Simplest, but can return the other clinic's documents | Yes, baseline in Section 5.2 |
| Readmission risk | **Graph model** over the clinic's linked tables (`src/rdl/`) | Uses the links between patients, admissions, labs and prescriptions; more complex to train | Yes, Section 5.6 |
| Readmission risk | **Flat-feature baseline**: one joined row per admission and a small model per clinic (`eval/baselines/flat_readmission.py`) | Simple and fast, but loses the links between tables | Yes, baseline in Section 5.6 |
| Lab-report reading | **Vision model** (`VLM_NIM`): the image goes to NIM `nvidia/nemotron-3.5-super-vl-120b-a12b` | One step; reads layout as well as text; needs the cloud, and the image is sent unredacted | Yes, Section 5.3 |
| Lab-report reading | **OCR plus chat model** (`OCR_LLM`): RapidOCR on the CPU, then the chat model turns its text into JSON | Runs air-gapped, and OCR is small and fast; the OCR text loses the table layout, so the model must pair names and values again | Yes, Section 5.3 |
| Lab-report reading | OCR-free document model such as Donut (Kim et al., 2022) | Reads a document image straight into structured output; needs fine-tuning on our report layout | No |
| Lab-report reading | Layout-aware document model such as LayoutLMv3 (Huang et al., 2022) | Uses the position of each word, so table columns stay together; needs labelled training data | No |
| Answer model | Fine-tuning the chat model on clinic data | Could fit the clinics' style; needs training data, GPU time and real records, which a synthetic project does not have | No (non-goal) |

## 3.3 Results of the measured alternatives

Each number below is quoted from its result file. The full results and their discussion are in the section named.

**Retrieval** (Section 5.2): RAGAS scores (Es et al., 2024), from `eval/results/ragas_aegismed.json` and
`eval/results/ragas_vanilla.json`.

| Metric | AegisMed retrieval | Vanilla RAG |
|---|---|---|
| Faithfulness | 0.961 | 0.964 |
| Answer relevancy | 0.833 | 0.795 |
| Context precision | 0.939 | 0.953 |

The two are close on every metric. The run covers the shared PubMedQA questions and the clinic-protocol questions
(Section 5.2). Both systems may search the `SHARED` corpus, so on the PubMedQA questions the tenant filter changes
little; what it prevents is the other clinic's documents reaching an answer. The same files count the retrieved
passages of the other clinic (`other_clinic_passages`): 4 for Vanilla RAG and 0 for AegisMed retrieval.

**Readmission risk** (Section 5.6): the same patients, split with seed 42, from
`eval/results/readmission_flat.json` and `eval/results/rdl_graph.json`.

| Clinic | Flat-feature AUROC | Graph model AUROC | Flat-feature F1 | Graph model F1 |
|---|---|---|---|---|
| `Clinic_A` | 0.772 | 0.626 | 0.360 | 0.154 |
| `Clinic_B` | 0.612 | 0.542 | 0.326 | 0.281 |

On these synthetic cohorts the flat-feature baseline scored higher than the graph model for both clinics, on both
metrics. The measured alternative therefore did not confirm the reason the graph model was chosen (Section 3.4).

**Lab-report reading** (Section 5.3): from `eval/results/vision_accuracy.json`.

| Method | Field accuracy | Mean latency |
|---|---|---|
| `VLM_NIM` | 1.0 (114 / 114 fields) | 16,980.0 ms |
| `OCR_LLM` | 1.0 (114 / 114 fields) | 3,047.1 ms |

Both methods read every field of the 10 reports correctly, and the OCR path was faster: 16,980.0 ms against
3,047.1 ms on average.

## 3.4 Why each choice was made

- **Hybrid deployment** keeps both modes real. The air-gapped mode is what a clinic without a cloud contract would
  run, and the cloud mode gives the larger models. It is also the only approach of the three that lets the team
  measure latency in both modes.
- **Tenant-filtered retrieval** follows from the project's first rule: one clinic's data never reaches the other
  clinic's answers. Vanilla RAG is kept only as the measured baseline that shows what the filter changes.
- **The graph model** was chosen because readmission depends on how a patient's admissions, labs and prescriptions
  link together, which one flat row per admission does not keep. The flat-feature model is the baseline that tests
  whether that pays off. On the synthetic cohorts it did not (Section 3.3): the flat model scored higher.
  Section 5.6 reports this comparison in full.
- **Two lab-report paths** were built because neither one covers every case. The vision model needs the cloud, so
  the OCR path is the only one that runs air-gapped. Measuring both on the same 10 images shows what the air gap
  costs in accuracy. On the 10 test reports it cost nothing, and the OCR path was faster (Section 3.3).
  RapidOCR was chosen as the OCR engine because it installs with pip, runs on the CPU, and its models ship inside
  the package, so it runs with no download. It runs PaddleOCR's PP-OCR models (Du et al., 2020)
  through ONNX Runtime.
- In both lab-report paths the model only reads values. The LOW, NORMAL or HIGH flag is always computed in code from
  the reference ranges (`flag_for` in `src/vision/vision_parser.py`), so a model's mistake cannot change a flag
  for a value it read correctly.

## 3.5 What was not tried

- **OCR-free and layout-aware document models** (Donut, LayoutLMv3). Both need fine-tuning on labelled reports
  of our layout, and the project has no GPU with enough memory for that training and no labelled real reports.
- **Fine-tuning the chat model.** The design ruled it out (design spec, section 3): the project uses no real
  patient data, and the free compute available would not cover it.
- **Other OCR engines**, such as Tesseract. RapidOCR met the needs above, and the 6-day timeline left no room to
  measure a second engine.

## References for this section

- Du, Y. et al. (2020). PP-OCR: A Practical Ultra Lightweight OCR System. arXiv:2009.09941.
- Es, S., James, J., Espinosa-Anke, L., & Schockaert, S. (2024). RAGAS: Automated Evaluation of Retrieval Augmented Generation. In Proceedings of EACL 2024: System Demonstrations. https://aclanthology.org/2024.eacl-demo.16/ (arXiv:2309.15217).
- Huang, Y. et al. (2022). LayoutLMv3: Pre-training for Document AI with Unified Text and Image Masking. ACM
  Multimedia 2022. arXiv:2204.08387.
- Kim, G. et al. (2022). OCR-free Document Understanding Transformer. ECCV 2022. arXiv:2111.15664.
- Lewis, P. et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. NeurIPS 2020.
  arXiv:2005.11401.
