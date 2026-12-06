# Section 2A — Literature review: RAG and its evaluation

<!-- Owner: M3. Outline: "Report section outline" in docs/tasks/M3.md. Every measured number comes from a file in eval/results/; none is typed by hand. -->

This section reviews the work that AegisMed-4M's retrieval layer and its evaluation build on: retrieval-augmented
generation, ways to score a RAG system without hand-written labels, the PubMedQA corpus the two clinics share, and
how one vector index can hold the data of several tenants. It reports no results of our own; those are in
Section 5.2.

## 2.1 Retrieval-augmented generation

Lewis et al. (2020) introduced retrieval-augmented generation (RAG). A retriever finds the passages most similar to a
question in a document index, and a generator writes the answer conditioned on those passages. Their retriever was
Dense Passage Retrieval (Karpukhin et al., 2020): the question and every passage are embedded as vectors, and
similarity between vectors ranks the passages. The index can be changed without retraining the model, and every
answer can point to the passages it was built from.

Both properties matter for a clinical assistant. A clinic's protocols change, and a new version can be indexed
the same day. A clinician should be able to check where an answer came from, so the passages are shown with the
answer as citations. This is also why retrieval is where tenant isolation must hold: whatever the retriever
returns is both put in front of the model and shown to the clinician. A passage from the other clinic that is
retrieved has leaked, even if the final answer never uses it.

AegisMed-4M follows the same pattern with off-the-shelf models: passages are retrieved by vector similarity from
Qdrant and passed to an existing chat model, and neither the retriever nor the generator is trained.

RAG has also been studied for medicine. Xiong et al. (2024) built a benchmark of medical question-answering datasets
(MIRAGE) and a toolkit (MedRAG) to compare medical corpora, retrievers and language models in a RAG pipeline, and
found that the choice of corpus and retriever changes how well a model answers. PubMedQA, our shared corpus
(Section 2.3), is one of the datasets in their benchmark.

## 2.2 Evaluating RAG without hand labels

A RAG system can fail in two places. The retriever can return passages that do not help, and the generator can
ignore them or add claims they do not support. Scoring both by hand needs annotators for every question and every
system variant. RAGAS (Es et al., 2024) instead uses a language model as the judge. The paper defines three
reference-free aspects: faithfulness, answer relevance and context relevance. We use the first two, plus the context
precision metric of the ragas library (Ragas, n.d.), which is not in the paper and needs one reference answer per
question.

- **Faithfulness** asks whether the answer is supported by the retrieved contexts. The judge splits the answer into
  separate statements, then checks each statement against the contexts. The score is the share of statements the
  contexts support. It measures grounding, not correctness: an answer that faithfully repeats a wrong passage still
  scores well. Breaking an answer into small claims and checking each against a source is also the idea behind
  FActScore (Min et al., 2023).
- **Answer relevancy** asks whether the answer addresses the question. The judge writes questions that the answer
  would answer, and the score is the mean cosine similarity between their embeddings and the embedding of the
  original question. It looks at neither the contexts nor correctness; an answer that only partly answers the
  question, or hedges, scores lower. The judge also marks each answer as noncommittal or not, and in ragas 0.4.4
  the score is 0 when it marks the answer noncommittal in all three tries. Our answer prompt tells the model to say
  so when the passages do not answer the question, so a correct "not in the passages" reply can score 0.
- **Context precision** (a library metric, not in the paper) asks whether the useful passages are ranked at the
  top. The judge decides, for each retrieved passage, whether it helps to reach the reference answer. The score is
  an average precision taken only at the ranks of useful passages: the precision at each such rank, summed and
  divided by the number of useful passages. A useless passage therefore lowers the score only when it is ranked
  above a useful one. We use the variant that compares against each question's `ground_truth`.

ARES (Saad-Falcon et al., 2024) scores the same aspects (context relevance, answer faithfulness and answer
relevance) but trains small judge models on synthetic data and uses a small set of human labels to put confidence
intervals on the scores. RAGAS needs no training step and no human relevance labels (the context precision we use
needs one reference answer per question), which is why it fits a project of this size, at the price of relying on a
single LLM judge.

**The limits of an LLM judge.** Zheng et al. (2023) studied strong LLMs as judges and found that they mostly agree
with human preferences, but also found biases: a preference for the answer shown first (position bias) and for
longer answers (verbosity bias), and limited ability to grade mathematical and reasoning questions. They also looked
for self-enhancement bias, a judge favouring answers it wrote itself, but could not establish it. For RAG scores
this means:

- The judge's own errors become noise in every metric. A judge that misses a subtle unsupported claim inflates
  faithfulness.
- When the same model writes the answer and judges it, self-enhancement may push scores up. Our run uses the
  same NIM chat model for both roles (Section 5.2), so its scores are best read as a comparison of two systems under
  the same judge, not as absolute quality.
- The scores depend on the judge model and the RAGAS version, and answer relevancy also on the embedding model
  (ours is `BAAI/bge-small-en-v1.5`, set in `src/core/embedding.py`), so they compare within one setup but not with
  numbers reported elsewhere.

**What RAGAS does not measure.** None of the three metrics asks whether a passage was *allowed* to be retrieved.
A protocol of the other clinic can be relevant to the question, can support the answer and can sit at rank 1, so it
can raise faithfulness and context precision while breaking isolation. RAGAS therefore cannot show that isolation
holds; we check that separately (Section 2.4 and Section 5.2).

## 2.3 PubMedQA as the shared corpus

PubMedQA (Jin et al., 2019) is a biomedical question-answering dataset built from PubMed abstracts. Each question
comes from the title of a research article, the context is the abstract without its conclusion, and the answer is
yes, no or maybe, with a long answer taken from the conclusion. Its expert-labelled subset, `pqa_labeled`, has 1,000
questions.

AegisMed-4M uses PubMedQA abstracts as the `SHARED` corpus, the part both clinics may retrieve. It fits well: it is
public and holds no patient data, its text is real biomedical writing, and every question comes with the abstract
that answers it, so a `ground_truth` can be taken word for word from a document instead of written by hand. Its
limit is that it is research literature, not clinic practice. It also cannot test isolation, because both clinics
may see it; that needs questions answered by one clinic's own protocols (Section 5.2).

## 2.4 Keeping tenants apart in one vector index

The retrieval store is a real attack surface, not only a theoretical one. Zeng et al. (2024) showed that
prompts written to make a RAG system repeat its retrieved contexts can extract private data from its retrieval store.
In a multi-tenant system the same weakness crosses tenants: anything the retriever can return to one clinic, an
attacker at that clinic can try to extract. Isolation therefore has to hold at retrieval time, before the model sees
the passages, not only in the wording of the answer.

When one search service serves several tenants, there are two common ways to store their documents.

1. **A collection per tenant.** Each clinic's documents live in their own collection, and a search for a clinic
   goes only to that collection. Isolation is structural: a query cannot match a collection it is not sent to. The
   costs are one index per tenant to create, keep in step and back up; shared documents either copied into every
   tenant's collection or searched in a second query whose results must be merged; and isolation still depends on
   the code that picks the collection name. Qdrant's documentation advises multiple collections "when you have a
   limited number of tenants that need strict isolation" (Qdrant, n.d.), which is close to our case of two clinics.
2. **One collection with a tenant field and a filter.** Every point carries a `tenant_id` in its payload, and every
   search adds a filter on it. Qdrant's documentation recommends this layout when many tenants share one deployment,
   and lets the `tenant_id` field be indexed with `is_tenant=True` so that each tenant's points are stored together
   (Qdrant, n.d.). Shared documents are stored once under their own scope (`SHARED` here) and admitted by the same
   filter. The risk moves to the filter: a search that forgets it returns every tenant's data.

**Where the filter runs matters.** Approximate nearest-neighbour indexes such as HNSW (Malkov & Yashunin, 2020)
return the top k vectors by similarity. If the filter is applied after the search (take the top k, then drop the
other tenant's results), a query whose best matches belong to the other clinic returns fewer than k passages, and in
the worst case none. If the filter is part of the query, only the allowed points are candidates, so the other
clinic's documents cannot take places in the top k. Filtering inside the query is therefore both the safer choice
and the one that keeps retrieval quality.

AegisMed-4M still takes the second layout, for two reasons. `SHARED` documents are stored and searched once,
instead of being copied into each clinic's collection or searched in a second query. And the Vanilla RAG baseline
must search the same collection, so that the two systems differ only in the filter. The layout is one Qdrant
collection, a `tenant_id` payload index with `is_tenant=True`, and a filter inside the query that admits only
`SHARED` and the caller's clinic (`src/rag/tenant_rag.py`); the baseline searches the same collection with no
filter. The acceptance tests check that the filter is inside the query: they search with the
exact text of the other clinic's protocol and require that it is never returned, and they require exactly k
passages even when the other clinic's documents are the best matches (`tests/acceptance/test_m3_rag.py`).

We found no peer-reviewed study that compares these two layouts for retrieval-augmented generation. The comparison
above rests on how the methods work and on vendor documentation; it is a design argument, not a measured result.

## 2.5 References

- Es, S., James, J., Espinosa-Anke, L., & Schockaert, S. (2024). RAGAS: Automated Evaluation of Retrieval
  Augmented Generation. In *Proceedings of the 18th Conference of the European Chapter of the Association for
  Computational Linguistics: System Demonstrations (EACL 2024)*, pp. 150–158.
  https://aclanthology.org/2024.eacl-demo.16/ (arXiv:2309.15217)
- Jin, Q., Dhingra, B., Liu, Z., Cohen, W. W., & Lu, X. (2019). PubMedQA: A Dataset for Biomedical Research
  Question Answering. In *Proceedings of EMNLP-IJCNLP 2019*. https://aclanthology.org/D19-1259/
  (arXiv:1909.06146)
- Karpukhin, V., Oğuz, B., Min, S., Lewis, P., Wu, L., Edunov, S., Chen, D., & Yih, W. (2020). Dense Passage
  Retrieval for Open-Domain Question Answering. In *Proceedings of EMNLP 2020*, pp. 6769–6781. arXiv:2004.04906.
  https://arxiv.org/abs/2004.04906
- Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Küttler, H., Lewis, M., Yih, W.,
  Rocktäschel, T., Riedel, S., & Kiela, D. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.
  In *Advances in Neural Information Processing Systems 33 (NeurIPS 2020)*. arXiv:2005.11401.
  https://arxiv.org/abs/2005.11401
- Malkov, Y. A., & Yashunin, D. A. (2020). Efficient and Robust Approximate Nearest Neighbor Search Using
  Hierarchical Navigable Small World Graphs. *IEEE Transactions on Pattern Analysis and Machine Intelligence*,
  42(4), pp. 824–836. arXiv:1603.09320. https://arxiv.org/abs/1603.09320
- Min, S., Krishna, K., Lyu, X., Lewis, M., Yih, W., Koh, P. W., Iyyer, M., Zettlemoyer, L., & Hajishirzi, H.
  (2023). FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text Generation. In
  *Proceedings of EMNLP 2023*, pp. 12076–12100. arXiv:2305.14251. https://arxiv.org/abs/2305.14251
- Qdrant (n.d.). Multitenancy. Qdrant documentation. https://qdrant.tech/documentation/manage-data/multitenancy/
- Ragas (n.d.). Context Precision. Ragas documentation.
  https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/context_precision/
- Saad-Falcon, J., Khattab, O., Potts, C., & Zaharia, M. (2024). ARES: An Automated Evaluation Framework for
  Retrieval-Augmented Generation Systems. In *Proceedings of NAACL 2024 (Volume 1: Long Papers)*, pp. 338–354.
  arXiv:2311.09476.
  https://arxiv.org/abs/2311.09476
- Xiong, G., Jin, Q., Lu, Z., & Zhang, A. (2024). Benchmarking Retrieval-Augmented Generation for Medicine. In
  *Findings of the Association for Computational Linguistics: ACL 2024*.
  https://aclanthology.org/2024.findings-acl.372/
- Zeng, S. et al. (2024). The Good and The Bad: Exploring Privacy Issues in Retrieval-Augmented Generation (RAG).
  In *Findings of the Association for Computational Linguistics: ACL 2024*.
  https://aclanthology.org/2024.findings-acl.267/
- Zheng, L., Chiang, W.-L., Sheng, Y., Zhuang, S., Wu, Z., Zhuang, Y., Lin, Z., Li, Z., Li, D., Xing, E. P.,
  Zhang, H., Gonzalez, J. E., & Stoica, I. (2023). Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena. In
  *Advances in Neural Information Processing Systems 36 (NeurIPS 2023), Datasets and Benchmarks Track*.
  arXiv:2306.05685. https://arxiv.org/abs/2306.05685
