# Dhara: current model shortlist and recommendation

## Google comparison update: 21 December 2026

The shortlist below omitted relevant current Google options. Nemotron remains a justified candidate, not a demonstrated winner over Google's models. For the verified CPU-only local environment, prioritize a bounded **EmbeddingGemma 2 text-only pilot**, retain Nemotron-3-Embed-1B as the GPU comparison, and preserve existing BGE/BM25 controls. This changes experimental priority, not the served system or an established accuracy ranking.

- **`google/embeddinggemma-2`**: released 6 October 2026; Apache 2.0; 270M parameters when loading only text/code, 740M across all modality encoders; 8,192-token context and 768-dimensional output. Google's guide supports disabling unused encoders. This makes it a plausible local experiment; runtime and memory on this PC are not measured. The guide requires Sentence Transformers 6.1.0 or later, so use an isolated environment rather than altering the working application. Use the official query/document prompts and rebuild the index. [Developer guide](https://developers.googleblog.com/embeddinggemma-2-the-developer-guide/), [model card](https://huggingface.co/google/embeddinggemma-2).
- **`gemini-embedding-2`**: current hosted Google embedding option; include as an optional API comparison if access, quota and cost permit. A local CUDA GPU is unnecessary for provider-side encoding. Record model ID, dimensions and task instructions and cache outputs; do not assume weights are downloadable. [Official API documentation](https://aistudio.google.com/docs/embeddings), [model specification](https://docs.cloud.google.com/gemini/platform/models/gemini/embedding-2).
- **Gemma 4 / Gemini generative models**: possible query-rewriting or shortlist-reranking experiments. They are not the same interface or objective as dedicated embedding models. Bengali generation capability does not establish cross-language provision-ranking accuracy. [Gemma 4](https://deepmind.google/models/gemma/gemma-4/), [Google language support](https://docs.cloud.google.com/gemini/platform/models/google-models#language-support).

EmbeddingGemma 2's reported multilingual MTEB **Mean(Task)** is 61.36, compared with its predecessor's 61.15 in Google's table. These are all-task aggregates; do not compare them numerically to the retrieval-only 71.04 in NVIDIA's Table 3. Neither source establishes a winner for Dhara. Multimodal/code improvements alone do not establish better Bangla legal text retrieval. [Google evaluation table](https://huggingface.co/google/embeddinggemma-2#benchmark-results).

Compare language-sliced provision nDCG and candidate coverage on the same development population, account for label uncertainty, and select before final held-out evaluation. No Google checkpoint was downloaded or executed in this update, and no API request was made.

Checked 15 December 2026 against official model cards, provider documentation and the authors' technical reports. This is a research recommendation, not a completed Dhara benchmark. No weights were downloaded, models trained, paid APIs called or configuration defaults changed. Hugging Face metadata and small model-card files were inspected using `hf`.

## Recommended next stack

**First-stage retrieval: `nvidia/Nemotron-3-Embed-1B-BF16`. Quality-oriented open reranking: `Qwen/Qwen3-Reranker-4B`.** Treat this as the first combination to benchmark, not an established replacement for the served system.

Use `microsoft/harrier-oss-v1-0.6b` as the smaller, straightforward independent retrieval challenger. Retain BGE-m3 as the existing control. If the hardware can support a larger quality experiment, compare `nvidia/Nemotron-3-Embed-8B-BF16`. For the newest relevant compact reranking challenger, test `nvidia/Nemotron-3.5-Rerank-1B-BF16`, whose card lists 30 November 2026.

The choice is based on retrieval-specific evidence, explicit Bengali coverage, accessible weights and implementation practicality. It is not a universal leaderboard ranking. The active GPU and API budget remain unconfirmed; the hardware branches below are provisional.

## Why update the earlier Qwen-only recommendation?

The search identified several relevant 2026 releases. NVIDIA's technical report, submitted 1 December, reports **MMTEB Retrieval nDCG@10 of 71.04 for its 1B text model and 75.45 for 8B**, versus **69.60 for Qwen3-Embedding-4B and 70.88 for Qwen3-Embedding-8B** in that table. These are author-reported comparisons on that suite, not scores measured on Dhara or proof of superiority on Bangla-to-English legal retrieval. The report also gives separate public/private RTEB averages; those should not be mixed with overall MTEB means. [Technical report, Tables 2–3](https://arxiv.org/html/2612.02850v1).

The same report explains that Nemotron 3.5 Embed adds image capabilities while preserving the corresponding Nemotron 3 text representations. For Dhara's structured HTML/text corpus, the text-only Nemotron 3 model is the economical experiment. A newer multimodal label does not itself supply a better text encoder. If Dhara later needs scanned documents, revisit 3.5. [Architecture and text compatibility](https://arxiv.org/html/2612.02850v1#S3.SS2).

## Embedding candidates

| Candidate | Primary-source facts | Recommendation for Dhara |
|---|---|---|
| `nvidia/Nemotron-3-Embed-1B-BF16` | Released 16 July 2026; approximately 1.14B parameters; 2,048-dimensional embeddings; Bengali among 34 evaluated languages; OpenMDW-1.1. [Card](https://huggingface.co/nvidia/Nemotron-3-Embed-1B-BF16). | First compact quality candidate. Text-specific, with stronger retrieval-specific published evidence than simply selecting the newest all-task leaderboard entry. |
| `microsoft/harrier-oss-v1-0.6b` | HF repository created 30 March 2026; 0.6B, 1,024 dimensions, MIT; language metadata includes `bn`. Microsoft reports about 69.0 on multilingual MTEB v2 overall. [Card](https://huggingface.co/microsoft/harrier-oss-v1-0.6b), [metadata](https://huggingface.co/api/models/microsoft/harrier-oss-v1-0.6b). | Efficient independent challenger with a familiar Sentence Transformers interface. The overall MTEB mean is not a retrieval-only score or a Dhara result. |
| `nvidia/Nemotron-3-Embed-8B-BF16` | Released 16 July 2026; approximately 8B, 4,096 dimensions, Bengali evaluated, OpenMDW-1.1. [Card](https://huggingface.co/nvidia/Nemotron-3-Embed-8B-BF16). | Quality-oriented larger experiment if GPU access supports it; index once, cache vectors, and measure actual inference memory. |
| `Qwen/Qwen3-Embedding-4B` | Multilingual, instruction-aware embedding model; Apache-2.0. The family explicitly includes Bengali. [Card](https://huggingface.co/Qwen/Qwen3-Embedding-4B), [family language list](https://github.com/QwenLM/Qwen3-Embedding#multilingual-support). | Strong research baseline, still valid. Do not call it the newest model or assume it beats newer alternatives. |
| `jinaai/jina-embeddings-v5-text-small` | Released 18 February 2026; multilingual task-specific model; 32K context; CC-BY-NC-4.0. Card and tensor metadata differ in parameter counting, so use a stated convention if reporting model size. [Card](https://huggingface.co/jinaai/jina-embeddings-v5-text-small). | Optional compact research comparator, lower priority than the two primary challengers; use the retrieval task and correct query/document roles. |
| `nvidia/Nemotron-3.5-Embed-1B-BF16` | Card lists release 20 October 2026 and 1.55B total parameters; adds a vision tower to the text model. [Card](https://huggingface.co/nvidia/Nemotron-3.5-Embed-1B-BF16). | Relevant latest-family check, but redundant for a first text-only bake-off if its compatible text model is already included. |

Harrier-27B and KaLM-Gemma3-12B were also inspected. Their aggregate benchmark standing does not establish better Bengali legal retrieval, and their sizes do not justify expanding Dhara's initial experiment queue. [Harrier family](https://huggingface.co/microsoft/harrier-oss-v1-0.6b), [KaLM card and license](https://huggingface.co/tencent/KaLM-Embedding-Gemma3-12B-2511).

## Reranking choices

Use the companion [reranker investigation](reranker-candidates-2026-12-15.md) for exact sources and additional candidates.

- **Quality reference:** Qwen3-Reranker-4B. Its Apache-2.0 weights and text-ranking interface make it a useful reproducible comparison. Jina's own matched-pool experiment reports higher MIRACL performance for Qwen3-4B than for Jina3.5; that is useful evidence against assuming the newest small model universally wins. [Qwen card](https://huggingface.co/Qwen/Qwen3-Reranker-4B), [matched-pool comparison](https://huggingface.co/jinaai/jina-reranker-v3.5).
- **New compact challenger:** Nemotron-3.5-Rerank-1B-BF16. Bengali appears explicitly in its text evaluation coverage, but major headline results are visual-document benchmarks, not a Bangladesh legal test. [Card](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-1B-BF16).
- **Compact listwise research alternative:** Jina-reranker-v3.5. Its noncommercial weight license and listwise candidate-context requirements differ from pointwise Qwen scoring. [Card](https://huggingface.co/jinaai/jina-reranker-v3.5).
- **Hosted quality comparator:** Cohere `rerank-v5.0-pro`, released 21 October 2026. Bengali is in the provider's language list. These facts support testing it, not claiming it is the best API on Dhara. [Release](https://docs.cohere.com/changelog/rerank-v5), [languages](https://docs.cohere.com/docs/rerank-overview).
- **Hosted decision-model ablation:** TypeSafe `jev-1.14.0`, available 14 October 2026. It can score relevance through typed judgments. Official documentation reviewed here does not establish Bengali legal quality; keep it a comparative experiment rather than the assumed foundation. [Versions](https://docs.typesafe.ai/models), [reranking example](https://github.com/TypeSafeAI/typesafe-playground/blob/main/docs/reranker.md).

## Hardware branches

These are planning recommendations, not measured fit or speed claims:

| Available resources | Initial queue |
|---|---|
| CPU only | Use existing cached BGE results; pilot Harrier before committing to full-corpus encoding. Hosted reranking is an option only with suitable data permission, access and budget. |
| T4 / 16 GB class | Harrier-0.6B or Nemotron-3-Embed-1B; Qwen3-Reranker-0.6B or a small-batch Nemotron3.5-1B pilot. Try Qwen3-4B only after a memory/latency test. |
| 24–48 GB | Nemotron-3-Embed-1B plus Qwen3-Reranker-4B; try the 8B embedder at modest lengths/batches if memory permits. Load stages sequentially when needed. |
| A100/H100 / 80 GB class | Compare 1B and 8B embeddings; use Qwen3-4B as the controlled reranking reference, then add one newest challenger. |

“BF16” in a checkpoint name is not a measured hardware compatibility guarantee. Follow the card's supported dtype, attention implementation and installed package requirements; run a short pilot before indexing the corpus. NVIDIA's current text-model card requires recent Transformers/Sentence Transformers versions, so use an isolated experimental environment and avoid upgrading the working demo in place.

## Integration details that matter for the actual result

The current `prefixes_for()` helper recognizes E5/BGE families. It will not automatically apply the required conventions for every recommended model. Nemotron uses `query: ` and `passage: `; Harrier demonstrates `prompt_name="web_search_query"`; Qwen uses a task instruction on queries. Verify the saved prompts and ensure each input is prefixed exactly once. Follow the detailed official model examples rather than the generic auto-generated snippet at the top of a Hub page.

Encode the corpus again for every new checkpoint/template. Equal vector dimensions do not make old BGE vectors compatible with Harrier/Qwen. Store exact revision, document/query template, dtype, normalization, truncation and corpus hash with each index. Preserve raw official text/citations for display.

Select the strongest first stage by **development candidate coverage at 50/100**, together with provision nDCG and resource cost. Compare rerankers on identical frozen candidates to isolate ranking quality, then separately measure each end-to-end system. Deduplicate to provisions while preserving the retrieved chunks that earned their scores. Inspect unjudged/ambiguous labels with humans; do not let Jev or another evaluated model define its own gold.

The bounded next run is: existing BGE control, Nemotron3-1B and Harrier0.6 first stages; then Qwen3-4B versus one compact/latest reranker on shared candidates. If an 8B pilot is feasible, substitute it for one small-model run rather than automatically evaluating every row above. Choose on development data, freeze the pipeline and evaluate once on the fresh confirmation set. Fine-tune only after this establishes the strongest zero-shot baseline.

## Limits of the recommendation

The live MTEB site was reachable but its complete dynamic rankings were not extractable in this research pass. Benchmark values above are identified as provider/report results with their named suites; no third-party leaderboard aggregate is treated as an authoritative current rank. Bengali language coverage, monolingual retrieval performance and Bangla-to-English legal retrieval are different evidence levels.

No verified benchmark establishes which candidate is best on Dhara. The recommended stack is my task-specific judgment from current evidence. GPU memory, latency, API access/cost, dataset rights and actual retrieval gains remain to be measured.
