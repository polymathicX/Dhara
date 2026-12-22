# Rerankers for Dhara: primary-source snapshot

Checked 15 December 2026. These are candidates, not measured Dhara winners. No weights were downloaded and no paid inference was run. Dhara needs Bangla questions scored against Bangla/English legal provisions; a model's aggregate or visual-document leaderboard rank does not establish that capability.

## Recommended bounded shortlist

1. **Qwen3-Reranker-4B** as the quality-oriented, permissively licensed text baseline, if compute permits. Use **Qwen3-Reranker-0.6B** for the smaller baseline.
2. **jina-reranker-v3.5** as the compact research challenger: recent domain-focused training, including legal material, and multilingual listwise ranking. Check its noncommercial license against the intended release/use.
3. **Nemotron-3.5-Rerank-1B-BF16** as the especially recent challenger with explicit Bengali evaluation coverage. Establish text-only performance locally before preferring it over a text-specialized model.

If a hosted comparator is affordable and appropriate for the shareable questions, use **Cohere Rerank 5 Pro** or **Jev 1.14**, not both by default. Select based on a development pilot on identical candidate lists. Jev is directly relevant to the user's interest, but the reviewed official docs did not establish Bangla legal accuracy.

## Open-weight candidates

| Model | Verified facts | Dhara assessment |
|---|---|---|
| `Qwen/Qwen3-Reranker-4B` | 4B; Apache-2.0; text relevance ranking; official examples customize instructions; smaller 0.6B and larger 8B variants exist. | Strong reproducible reference. Follow the model's scoring/prompt implementation and pin its revision. [Official card](https://huggingface.co/Qwen/Qwen3-Reranker-4B), [official family language list](https://github.com/QwenLM/Qwen3-Embedding#multilingual-support). |
| `jinaai/jina-reranker-v3.5` | 0.6B listwise Qwen3-based model; 131K combined context; CC-BY-NC-4.0. The provider's unified top-100 protocol reports MIRACL nDCG@10 74.11 versus 76.56 for Qwen3-Reranker-4B. | Useful compact challenger, not a universally superior replacement. Its listwise attention differs from independent pair scoring. [Official card](https://huggingface.co/jinaai/jina-reranker-v3.5). |
| `nvidia/Nemotron-3.5-Rerank-1B-BF16` | Released 30 November 2026; actually 1.55B parameters; OpenMDW-1.1; 32,768 context; text evaluation covers 34 languages including Bengali. | Recent and relevant, but primary reported benchmarks include visual-document tasks. The card lists A100/H100/GB200 infrastructure, not a demonstrated minimum VRAM. Local fit/performance is unknown. [Official card](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-1B-BF16). |
| `nvidia/Nemotron-3.5-Rerank-8B-BF16` | Released 20 October 2026; 8.38B parameters; OpenMDW-1.1; text/image reranking with Bengali among evaluated languages. | Expensive experimental upper comparison, not the first choice for a constrained text-only workflow. Its headline ViDoRe status concerns visual retrieval. [Official card](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-8B-BF16). |
| `srpone/zoowork-instinct-reranker-4b` | Apache-2.0; merged Qwen3.5-based model; independent pair scoring and 2,048-token document limit. Authors report MIRACL 74.82 versus Qwen3-Reranker-4B 75.43 in their protocol. | New December watchlist, not evidence of a better Bangla legal reranker. A provider's fixed decision threshold is not a validated Dhara abstention rule. [Official card](https://huggingface.co/srpone/zoowork-instinct-reranker-4b), [paper submitted 1 December](https://arxiv.org/abs/2612.00868). |
| `zeroentropy/zerank-2-reranker` | 4B Qwen3-based text cross-encoder; Apache-2.0; 32K context. The card emphasizes English and includes legal evaluation. | Additional candidate if resources remain; Bengali effectiveness was not established. Raw score conventions changed in May 2026; use the pinned interface. [Official card](https://huggingface.co/zeroentropy/zerank-2-reranker). |

Jina's official model page gives 27 July 2026 as the v3.5 release date; a later HF announcement is dated 5 August. Its legal/multilingual training is described by the authors; these are not Dhara tests. [Jina model page](https://jina.ai/models/jina-reranker-v3.5/), [author release description](https://www.elastic.co/search-labs/blog/jina-reranker-35-legal-medical-structured-data).

## Hosted candidates

- **Cohere `rerank-v5.0-pro` / `rerank-v5.0-fast`:** released 21 October 2026; 32K context; multilingual. The Pro variant targets quality, Fast throughput. Bengali appears in the official Rerank language list. Proprietary hosted/dedicated deployment differs from a freely downloadable checkpoint. [Official release](https://docs.cohere.com/changelog/rerank-v5), [language list](https://docs.cohere.com/docs/rerank-overview).
- **Voyage `rerank-3` / `rerank-3-lite`:** active from 29 September 2026, 32K per query/document pair. Current provider recommendation replaces the older 2.5 family; multilingual claims do not establish a Bengali legal result. [Current model documentation](https://docs.voyageai.com/docs/reranker), [lifecycle dates](https://docs.voyageai.com/docs/choose-a-model).
- **TypeSafe `jev-1.14.0`:** newest release in the official model page, available 14 October 2026. Typed Choice/Score/Noul decisions can score candidates. Pin the version rather than a changing alias. Review did not establish a Bengali-specific benchmark. [Model versions](https://docs.typesafe.ai/models), [official reranking example](https://github.com/TypeSafeAI/typesafe-playground/blob/main/docs/reranker.md).

## Evaluation controls

Use the same frozen candidates for the reranker comparison; measure upstream candidate coverage separately. Preserve the exact retrieved chunks and citation context, verify truncation, and keep gold provision identifiers out of instructions except as the candidate's ordinary citation metadata. Never pass the gold answer as a hint.

Evaluate candidate depths such as 20, 50 and 100 on development data rather than assuming bigger lists improve listwise scoring. Jina's own experiment found different optima for BM25 and semantic candidates; those optima should not be copied to Dhara. [Provider candidate-depth study](https://www.elastic.co/search-labs/blog/jina-reranker-candidate-pool-size).

Record model revision or API version, instruction/rubric, candidates, order, text lengths, scores, failures, latency and cost. Use reviewed human qrels for the model comparison; do not use a candidate model to certify its own gold labels. Evaluate a frozen final choice once on confirmation data.

Not checked: local GPU memory/latency, live API accessibility/prices, or actual Dhara quality. Latest release date and global averages are selection aids, not a substitute for the paired development experiment.
