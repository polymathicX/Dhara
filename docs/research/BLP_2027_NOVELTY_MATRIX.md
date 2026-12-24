# Novelty matrix for the BLP 2027 cue study

Checked 25 December 2026. Owner: Sarwad. Recheck on 4 January and before the 7 February manuscript freeze.

## The gap in one paragraph

Recent systems for lay legal questions add decomposition, terminology expansion or rewriting and report that the whole pipeline improves. In the papers below, none holds a question fixed, adds only the legal issue, and compares the result with a wrong issue. The closest paper asks for this kind of control. No paper here tests it in Bangla, or with questions in one language and statutes in another. Our contribution is that controlled measurement, with reviewed paired variants, intervals, and a split between finding the Act and finding the section.

**What would remove the novelty:** a paper that appends an isolated issue statement to a fixed lay narrative and measures statute retrieval against a wrong-issue control. If one appears, we narrow to the Bangla-to-English setting and the everyday-versus-legal wording result (C2 versus C3).

## Matrix

"Read" says how much of the paper was checked. Do not cite a detail from a partly read paper without opening it.

| Study | Questions | Compares versions of the same question? | Wrong Act versus wrong section? | Statistics | What it leaves for us | Read |
|---|---|---|---|---|---|---|
| [Shibli et al., Oct 2026](https://arxiv.org/abs/2610.38336), Arabic narratives to Saudi statutes. **Closest.** | 200 synthetic cases, 265 words on average, 381 articles from two laws | No. LLM decomposition against the full narrative, as a whole pipeline. They say "a channel-level ablation and an undecomposed control are needed". | No | None reported | The missing control, real questions, a large corpus, intervals | Full |
| [LegalMALR, Jan 2026](https://arxiv.org/abs/2601.17692), Chinese | STARD, plus 118 hard queries (40 characters on average) | No. Agents rewrite, and ablations cover the whole agent stage. | No | Variation across rollouts only, in the part read | Which added information produces the gain | Through section 4.3 |
| [CLAREX, Dec 2026](https://arxiv.org/abs/2612.25402), Persian | 1,999 real consultations | No. It removes system components, not query content. | Not seen | Point estimates | The same | Through section 3.3 |
| [STARD, 2024](https://aclanthology.org/2024.findings-emnlp.625/), Chinese | 1,543 real queries, 27 words on average | No. Annotators turn lay facts into legal facts while labelling. | Not seen | Annotator agreement | Tests whether that conversion helps a retriever | Sections 3–4 and 9 |
| [bBSARD, 2024](https://arxiv.org/abs/2412.07462), French and Dutch | 1,108 citizen questions, 14–15 words | Translation only, and the translator saw the relevant article | No | None reported | Variants written from the question alone, and longer narratives | Full |
| [Reza et al., NORA 2026](https://aclanthology.org/2026.nora-1.8/), Bengali | 1,100 legal queries over 735 Acts, labelled "known-item (act cited)" | No. It changes how documents are represented. | Act level only | Paired bootstrap | Questions that do not cite the Act, at section level | Query sections and appendices C and E |
| [Mahadi et al., NLLP 2026](https://aclanthology.org/2026.nllp-1.24/), Bangladesh | 150 written multiple-choice questions, two languages | Context with and without the governing provision. No question variants. | No. They cannot report Recall@k on the bar-exam questions, which have no provision labels. | Grouped bootstrap | We reuse their questions, with credit, for open retrieval | Data, limitations and statistics sections |
| [BaLeQA, Dec 2026](https://arxiv.org/abs/2612.25477), Bangla | Bar and judicial exams, median 13 words | Option order and prompts, on the same items | Not a retrieval paper | Not checked | Citizen questions and retrieval | Through section 5.1 |
| [Mina, 2025](https://arxiv.org/abs/2511.08605), Bangladesh | Bar exams | No | No retrieval metrics | Averages over runs | Act-then-section search already exists, so it is not our contribution | Main sections |
| [LegalRAG, 2025](https://arxiv.org/abs/2504.16121), Bangla | 168 GPT-4o question pairs on police gazettes | No. Formal and colloquial questions are mixed, not compared. | No retrieval metrics | Mean and SD | Paired wording comparison | Nearly full |
| [Bangladesh smartphone RAG, Sep 2026](https://arxiv.org/abs/2609.24177) | 50 Bangla queries over an English-only corpus | No | No retrieval metrics (ROUGE-L) | None | Actual cross-language retrieval measurement | Full |
| [Mandiga et al., 2026](https://aclanthology.org/2026.uncertainlp-main.34/), general English QA | LLM paraphrases of the same query | Yes, paraphrases that keep the meaning | Not applicable | Query bootstrap | Which *information*, not which wording, and a legal setting | Method and appendix passages |
| [Cross-Lingual Cost, 2025](https://aclanthology.org/2025.arabicnlp-main.6/), Arabic and English | Synthetic questions, including a UAE law benchmark | Language combinations | No | 95% intervals | Shows that language mismatch costs retrieval. We show that it is not the main cost here. | Method and result passages |
| [Public defenders, 2026](https://arxiv.org/abs/2601.14348), English | 170 real practitioner queries, about 9 words | Query expansion only | No | Five seeds with intervals | Lay users who tell stories | Through section 5 |

Typical question length matters here. The benchmarks above use questions of roughly 9 to 27 words where reported, apart from the synthetic Arabic narratives. The median citizen question in our legacy pool has 66.5 words.

## Claims we must not make

- First Bangla legal benchmark, first Act-then-section system, or first query rewriting for lay legal questions. All exist.
- That citizens "ask badly". Their narrative carries signal, and removing it lowers retrieval.
- That stating the issue *causes* the citizen/control gap, until the paired study is complete. The oracle ladder is an upper bound that uses the gold section heading.
- That a model "does not know Bangla" because of who built it. Bangla control stems reach 66.7% Hit@10 on English-only law with the same encoder. The team's decision not to test Nemotron stands for a different reason: reranking lowered quality, and the missing information is in the query, so another encoder or reranker does not answer our question.

## Search record

Searches on 25 December 2026 covered lay narrative statute retrieval, issue extraction, verbose-query reduction in dense retrieval, and Bangla legal retrieval benchmarks. This was a focused search, not a systematic review. Still to check: citations to Shibli et al. and STARD, the JURIX, ICAIL and NLLP 2026 proceedings, and the COLIEE statute-retrieval task papers.
