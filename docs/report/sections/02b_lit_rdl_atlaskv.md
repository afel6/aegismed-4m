# Section 2B — Literature review: relational deep learning and AtlasKV

## Learning from linked clinical tables

[Fey et al. (2024)](https://proceedings.mlr.press/v235/fey24a.html) introduce relational deep learning
(RDL) as a way to learn directly from connected database tables. Rows become nodes, while primary–foreign
key relationships become edges in a temporal heterogeneous graph. A graph neural network can therefore
combine a record's attributes with information from related records. This approach reduces dependence on
manually joining and aggregating tables into a single feature matrix. Its relevance to clinical records is
the ability to preserve relationships between patients, admissions, laboratory results, and prescriptions.

[Robinson et al. (2024)](https://proceedings.nips.cc/paper_files/paper/2024/hash/25cd345233c65fac1fec0ce61d0f7836-Abstract-Datasets_and_Benchmarks_Track.html)
provide an empirical foundation through RelBench, a benchmark of relational databases and prediction tasks.
They compare learned graph models with tabular approaches based on manually engineered features. RelBench
turns the general argument for learning across tables into an evaluable question: whether relationships
provide useful predictive information without extensive task-specific feature engineering. Its findings
motivate comparison in AegisMed-4M, but do not establish performance on this project's synthetic patients.

[Chen et al. (2025)](https://proceedings.mlr.press/v267/chen25ad.html) develop RelGNN to better reflect
the structure of relational databases. Atomic routes connect source and destination entities through
relational paths, and composite message passing combines these routes with graph attention. The approach
addresses redundant aggregation and information mixing around many-to-many relationships. It provides an
architectural reference for clinical tables. AegisMed's readmission model is a generic heterogeneous GNN
(`HeteroConv` with `SAGEConv` layers in `src/rdl/model.py`) and does not implement RelGNN's atomic routes or
composite message passing.

In the [AegisMed-4M design](https://github.com/afel6/aegismed-4m/blob/main/docs/superpowers/specs/2026-11-30-aegismed-4m-design.md), these ideas support
the readmission predictor. A relational model can learn through links between records, while the
flat-feature baseline receives an aggregated table. Their comparison should use the same prediction
target, eligible records, and information cutoff. M5's contribution is separate: it prepares public
biomedical knowledge for answer context, rather than training the patient-level predictor.

## AtlasKV and the project's pruned-context path

[Huang et al. (2025)](https://arxiv.org/html/2510.17934v1) introduce AtlasKV, subsequently published at
[ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/ca92ff06d973ece92cecc561757d500e-Abstract-Conference.html).
Its KG2KV procedure converts knowledge-graph triples into query/key/value text and embeddings. Learned
KG-specific query and projection heads connect that knowledge to the language model's attention.
Hierarchical key-value pruning (HiKVP) narrows the knowledge considered during inference, reducing the
amount of graph information that must be processed together. Adapting to new knowledge without retraining
follows initial training of the additional components; the complete method is not training-free. The
paper therefore describes knowledge integration inside the model's attention, rather than simply adding
retrieved triples to a prompt.

AegisMed-4M uses the name **AtlasKV-inspired** for its implemented
[context-selection path](https://github.com/afel6/aegismed-4m/blob/main/src/atlaskv/context.py). It matches complete normalized entity names
in the question, collects a bounded-hop neighborhood, keeps a top-ranked subset with a deterministic
heuristic, and serializes those triples into the prompt. A readmission-risk triple can be appended if it
belongs to the requesting clinic. This implements selective graph context through text. It does not
reproduce KG2KV or HiKVP, integrate a billion-scale graph, or train the original method's attention additions.

The project evaluates its pruned-context path with cloud-generated answers. Air-gapped execution,
VRAM measurements, and the separate Kaggle T4 KV-cache experiment were not run. The project's measured
results are limited to the committed graph statistics and context build time, full versus
pruned context size, and cloud answer latency. Section 5.4 identifies their evidence files. The original
paper's performance and memory results are not measurements of AegisMed-4M.

## Hetionet as shared biomedical knowledge

[Himmelstein et al. (2017)](https://pmc.ncbi.nlm.nih.gov/articles/PMC5640425/) describe Hetionet in their
study of systematic drug repurposing. Hetionet integrates biomedical entities and typed relationships
from public resources, connecting compounds, diseases, genes, symptoms, and other biological concepts.
Its heterogeneous structure allows paths across these different forms of evidence. This is the paper
explicitly identified by the [Hetionet repository](https://github.com/hetio/hetionet) as the dataset's
reference. The repository also distinguishes its original CC0 contributions from the licences of
integrated sources, which are documented for the retained relationships in Section 5.4.

For AegisMed-4M, readable subject–predicate–object triples offer compact, inspectable context. M5 resolves
identifiers to stored node names, retains selected relationship types, and removes duplicate named
triples. The public records use `tenant_scope="SHARED"` and `source="hetionet-v1.0"`, allowing downstream
answers to expose the selected triples. Public biomedical context and clinic-specific predictions
serve different purposes, even when they appear in the same answer. Association, co-occurrence, and
similarity edges must retain their meanings rather than being presented as treatment evidence.

The capped graph extract limits which entities and paths can be retrieved, and stored names do not
resolve synonyms or ambiguous clinical language by themselves. Thus, the literature motivates the
architecture while the project's own evaluation must establish its usefulness and resource requirements.

## References

1. Fey, M., Hu, W., Huang, K., Lenssen, J. E., Ranjan, R., Robinson, J., Ying, R., You, J., and Leskovec, J.
   (2024). *Position: Relational Deep Learning — Graph Representation Learning on Relational Databases*.
   Proceedings of ICML, PMLR 235, 13592–13607.
   Publisher record: [https://proceedings.mlr.press/v235/fey24a.html](https://proceedings.mlr.press/v235/fey24a.html).
2. Robinson, J., Ranjan, R., Hu, W., Huang, K., Han, J., Dobles, A., Fey, M., Lenssen, J. E., Yuan, Y.,
   Zhang, Z., He, X., and Leskovec, J. (2024). *RelBench: A Benchmark for Deep Learning on Relational
   Databases*. NeurIPS 37, Datasets and Benchmarks Track. DOI: 10.52202/079017-0672.
   Publisher record: [https://proceedings.nips.cc/paper_files/paper/2024/hash/25cd345233c65fac1fec0ce61d0f7836-Abstract-Datasets_and_Benchmarks_Track.html](https://proceedings.nips.cc/paper_files/paper/2024/hash/25cd345233c65fac1fec0ce61d0f7836-Abstract-Datasets_and_Benchmarks_Track.html).
3. Chen, T., Kanatsoulis, C., and Leskovec, J. (2025). *RelGNN: Composite Message Passing for Relational
   Deep Learning*. Proceedings of ICML, PMLR 267, 8296–8312.
   Publisher record: [https://proceedings.mlr.press/v267/chen25ad.html](https://proceedings.mlr.press/v267/chen25ad.html).
4. Huang, H., Tsang, H. T., Bai, J., Peng, X., Zhang, G., and Song, Y. (2025). *AtlasKV: Augmenting LLMs
   with Billion-Scale Knowledge Graphs in 20GB VRAM*. arXiv:2510.17934v1; subsequently ICLR 2026.
   Verified preprint: [https://arxiv.org/html/2510.17934v1](https://arxiv.org/html/2510.17934v1);
   publisher record: [https://proceedings.iclr.cc/paper_files/paper/2026/hash/ca92ff06d973ece92cecc561757d500e-Abstract-Conference.html](https://proceedings.iclr.cc/paper_files/paper/2026/hash/ca92ff06d973ece92cecc561757d500e-Abstract-Conference.html).
5. Himmelstein, D. S., Lizee, A., Hessler, C., Brueggeman, L., Chen, S. L., Hadley, D., Green, A.,
   Khankhanian, P., and Baranzini, S. E. (2017). *Systematic integration of biomedical knowledge
   prioritizes drugs for repurposing*. eLife, 6:e26726. DOI: 10.7554/eLife.26726.
   Full text: [https://pmc.ncbi.nlm.nih.gov/articles/PMC5640425/](https://pmc.ncbi.nlm.nih.gov/articles/PMC5640425/).
6. Hetionet maintainers. *Hetionet: an integrative network of disease*.
   Dataset repository, citation, and licensing guidance: [https://github.com/hetio/hetionet](https://github.com/hetio/hetionet).
