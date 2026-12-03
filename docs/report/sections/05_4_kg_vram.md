# Section 5.4 — Knowledge graph and context evaluation

> Working draft: graph statistics are now supported by a committed results file. Context build time, full versus pruned context size, and cloud answer latency await the forthcoming benchmark artifacts. Air-gapped execution, VRAM measurements, and the Kaggle T4 experiment were not run.

## Knowledge source and triple construction

The public knowledge source is Hetionet v1.0, introduced by Himmelstein et al. in their study of biomedical knowledge integration for drug repurposing [1]. M5's [triple builder](../../../src/kg/build_triples.py) downloads the official node table and compressed edge file. It resolves node identifiers to their exact stored names, retains the configured relationships, and removes duplicate named triples. The retained mappings are defined in the implementation:

| Hetionet metaedge | Exported predicate |
|---|---|
| `CtD` | `treats` |
| `CpD` | `palliates` |
| `DaG` | `associates_gene` |
| `DpS` | `presents_symptom` |
| `CcSE` | `causes_side_effect` |
| `DrD` | `resembles` |

Generated records use `tenant_scope="SHARED"` and `source="hetionet-v1.0"`, because they represent public biomedical knowledge. The Parquet columns are `subject`, `predicate`, `object`, `tenant_scope`, and `source`. The loader preserves the stored scope and source, so a clinic-specific record supplied in another file is not silently converted into shared knowledge.

The builder applies its `max_triples` cap after filtering and deduplication. Its selection policy, `predicate-subject-round-robin-sha256-v1`, alternates between nonempty predicate groups and between subjects within each group. SHA-256 ordering makes the choice deterministic for the same input content. Exhausted groups leave the rotation. This distributes the available space across relationship families and subjects instead of allowing input-file order to decide the subset. It is a coverage heuristic; its effect on answer quality has not been established.

The build limit and the later question-time `top_k` limit serve different purposes: the former bounds the stored graph, while the latter bounds the graph facts selected for a question. The committed graph-statistics file records the exported counts, but does not record the effective build cap; the cap is not inferred from the observed row count.

The output uses Zstandard compression and stores source hashes, the selection policy, and the cap as Parquet metadata. The command-line builder emits JSON diagnostics containing output rows, bytes, predicate counts, and hashes. Those diagnostics support the team's evidence collection; the report's numerical results must come from the agreed committed results file. The download URLs track the upstream branch, so the recorded input hashes are needed to identify the bytes used for a particular artifact.

## Source attribution and licences

The Hetionet repository releases its original content under CC0 and asks users to consider each integrated resource's licence [2]. Its TSV format omits the detailed per-node and per-edge licence properties available in the JSON and Neo4j exports. Consequently, the dataset label alone does not establish the licence of every underlying contribution.

The table records the historical source terms documented by the Hetionet integration project and PharmacotherapyDB [3, 4]. It is attribution for the versions used in Hetionet, rather than a statement about current source releases.

| Retained relations | Source and recorded terms |
|---|---|
| `CtD`, `CpD` | PharmacotherapyDB original content is CC0. Its contributing resources include LabeledIn, described as public domain; MEDI and PREDICT, CC BY-NC-SA 3.0; and EHRLink, for which no licence is specified. |
| `DaG` | DISEASES: CC BY 4.0; DisGeNET: ODbL; GWAS Catalog: custom EBI terms in the historical licence table; DOAF: no licence listed. |
| `DpS`, `DrD` | Derived from MEDLINE co-occurrence. Hetionet's historical table records custom NLM terms for MEDLINE and categorizes it as U.S. government material. |
| `CcSE` | SIDER: CC BY-NC-SA 4.0. |

Node names also have source provenance: DrugBank supplies compound identifiers and names, Disease Ontology supplies diseases, Entrez Gene supplies genes, MeSH supplies symptoms, and SIDER/UMLS supplies side-effect terminology [1, 3]. The historical table lists Disease Ontology as CC BY 3.0 and records custom terms for DrugBank, Entrez Gene, and MeSH. PharmacotherapyDB specifically notes that its DrugBank source requires permission for commercial reuse [4].

Hetionet's integration notebook marks its derived treatment, palliation, symptom, and disease-resemblance edges as CC0, while the underlying-source qualifications above remain relevant [5]. Some historical records differ: the licence table records custom EBI terms for GWAS Catalog, whereas the disease-gene compiler annotates that contribution as CC BY 4.0; DrugBank's table entry uses custom terms while the node-integration metadata uses CC BY-NC 4.0 [3, 5, 6]. These differences are retained rather than treating the complete exported graph as uniformly CC0.

## Implemented AtlasKV-inspired context path

The merged [knowledge-context module](../../../src/atlaskv/context.py) builds a separate permitted graph for each clinic, using public `SHARED` triples and that clinic's own triples. Entity linking uses complete names from triple subjects and objects. Text is normalized for accents and letter case, including Turkish variants of the letter I. At each position in the question, the matcher prefers the longest matching name. A single-token name written entirely in capitals requires matching case, reducing accidental matches between gene symbols and ordinary words.

The module collects a bounded neighborhood around matched entities. Traversal treats adjacency as undirected, while retained triples preserve their original subject, predicate, and object. A deterministic ranking favors nearby facts, directly named endpoints, predicate words overlapping the question, and less common entities; file order breaks remaining ties. It keeps the highest-ranked subset under `top_k`. A readmission-risk triple may then be appended separately, provided it belongs to the requesting clinic.

The [supervisor](../../../src/pipeline/supervisor.py) passes the serialized facts to the answer prompt and exposes the selected records as `triples_used`. The [prompt builder](../../../src/pipeline/prompt.py) applies a shared input-size budget, so selection alone does not prove that every listed record influenced the generated answer.

This is an **AtlasKV-inspired** pruned-context path. It places readable triples in the prompt and does not implement the original paper's trained knowledge-graph attention components or inject a knowledge-graph key-value cache. The original AtlasKV method is discussed separately in Section 2b.

## Recorded graph distribution

The counts below were read directly from [`eval/results/kg_triples.json`](https://github.com/afel6/aegismed-4m/blob/98623fa0a89f79490b98d64c68a3dcdfe8737d39/eval/results/kg_triples.json) at repository revision `98623fa0a89f79490b98d64c68a3dcdfe8737d39`. The file identifies the measured artifact as `data/med_triples.parquet` and its source as `hetionet-v1.0`. The JSON field associated with each reported value is included for traceability.

| Exported predicate | Number of triples | JSON field |
|---|---:|---|
| `treats` | 755 | `per_predicate.treats` |
| `palliates` | 390 | `per_predicate.palliates` |
| `associates_gene` | 12,623 | `per_predicate.associates_gene` |
| `presents_symptom` | 3,357 | `per_predicate.presents_symptom` |
| `causes_side_effect` | 32,332 | `per_predicate.causes_side_effect` |
| `resembles` | 543 | `per_predicate.resembles` |
| **Total exported triples** | **50,000** | `total` |

The same result file records **1,242 distinct subject names** (`distinct_subjects`) and **8,948 distinct object names** (`distinct_objects`). These are separate counts; their sum is not a count of unique biomedical entities.

The artifact's recorded SHA-256 is `272f90ee770f367fc347eaffdfb1a92f22f50b4a91ff913d7b08e2bcccce1781` (`sha256`). These results describe the exported graph's contents. They do not measure question-time context size, context construction time, answer latency, GPU memory, or downstream answer quality.

## Evaluation scope and experiments not run

The revised project evaluation uses the AtlasKV-inspired pruned-context path with cloud-generated answers. No local language model was used for this evaluation.

| Excluded evaluation | Status | Consequence for this report |
|---|---|---|
| Air-gapped execution with a local model (`AIRGAPPED_LOCAL`) | **Not run** | No measured claim about offline end-to-end behavior or local-model latency |
| VRAM measurements | **Not run** | No measured GPU-memory usage or memory-saving claim |
| Kaggle T4 KV-cache experiment | **Not run; dropped** | No cache-reuse comparison or Kaggle performance result |

The offline capability of the triple builder is separate from an air-gapped language-model evaluation. Producing or loading a Parquet file does not demonstrate that the complete assistant ran without a network connection.

## Context and cloud measurements: results pending

The remaining planned measurements are the AtlasKV-inspired context's build time, full versus pruned context size, and cloud answer latency. They will be reported from the actual benchmark artifact or artifacts committed under `eval/results/`. Their filenames and field names have not yet been supplied, so this draft does not invent them.

| Measurement | Result | Evidence to retain when available |
|---|---|---|
| AtlasKV-inspired context build time | Pending committed run | Recorded stage boundaries, timing units, and aggregation method |
| Full context size | Pending committed run | Definition of the unpruned context and recorded size unit |
| Pruned context size | Pending committed run | The matching question/configuration and the same size unit as the full context |
| Cloud answer latency | Pending committed run | Cloud model, request scope, timing units, and aggregation method |

Context build time must be identified as the context operation actually timed, rather than substituted with the offline Hetionet-to-Parquet conversion time. Full and pruned context sizes must use a comparable definition and unit, such as the recorded token or character count. Neither graph row count nor file size substitutes for a prompt-context measurement.

Cloud answer latency describes the request timing defined by the benchmark. It must not be presented as local-model inference latency, isolated GPU computation time, or a measurement of the cloud provider's VRAM. When the evidence arrives, the report will retain the actual model, mode, question set, stage scope, units, and run settings recorded in the files. A smaller context alone does not demonstrate faster answers or better answer quality.

<!-- M5_RESULTS_PENDING: Fill only the context build-time, full/pruned context-size and cloud answer-latency results from actual committed eval/results artifacts. Add their real filenames, revisions and JSON fields. Keep air-gapped execution, VRAM and Kaggle marked Not run. Remove the draft notice when the remaining evidence-backed results are complete. -->

## Limitations

The stored artifact is a capped subset of a single public graph. The cap removes edges and can break useful paths, while the selection heuristic prioritizes coverage rather than clinical importance. Replacing identifiers with names can merge distinct entities, and the compact export omits original identifiers, confidence scores, supporting publications, and detailed edge-level provenance.

Question linking is lexical. It can miss synonyms, abbreviations, misspellings, partial names, and reordered phrases. Normalization can also merge different names. The ranking has no learned biomedical relevance model, and the presence of a graph edge alone does not establish a patient's diagnosis or a suitable treatment. The effect of these choices on answer quality requires a separate evaluation; neither the literature nor the successful construction of the Parquet file supplies that evidence.

## References

1. Himmelstein, D. S., et al. (2017). *Systematic integration of biomedical knowledge prioritizes drugs for repurposing*. eLife, 6:e26726. [DOI](https://doi.org/10.7554/eLife.26726); [full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC5640425/).
2. Hetionet maintainers. [Repository, available formats, and licensing guidance](https://github.com/hetio/hetionet).
3. Hetionet integration project. [Historical source-licence table](https://github.com/dhimmel/integrate/blob/d482033bcaa913a976faf4a6ee08497281c739c3/licenses/README.md).
4. PharmacotherapyDB maintainers. [Source integration and licensing](https://github.com/dhimmel/indications/blob/gh-pages/README.md#license).
5. Hetionet integration project. [Network construction and licence annotations](https://github.com/dhimmel/integrate/blob/d482033bcaa913a976faf4a6ee08497281c739c3/integrate.ipynb).
6. Hetionet integration project. [Disease-gene source compilation](https://github.com/dhimmel/integrate/blob/d482033bcaa913a976faf4a6ee08497281c739c3/compile/DaG-association.ipynb).
