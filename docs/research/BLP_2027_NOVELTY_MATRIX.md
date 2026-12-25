# Novelty matrix for the BLP 2027 paper

Checked 25 December 2026. Owner: Sarwad. Check again on 4 January and before the 7 February freeze.

The first part covers the current paper: [answered questions and why synthetic ones do not replace them](BLP_2027_TEAM_PLAN.md). The second part covers the earlier study of question wording, which the paper uses as motivation.

## The gap in one paragraph

Papers on statute retrieval for lay people report ever better scores on BSARD, STARD and similar sets. We found none that says how many test questions need a section that already answered a training question, or what is left of a gain without those training questions. We find 72% to 99%, and with our adapter no gain left. This also explains a puzzle about synthetic questions. They differ from real ones in two ways at once: how they are worded, and which sections they ask about. Earlier work reports one difference or the other and usually blames wording. We vary the two separately and find that the sections matter more, with wording second. For Bangla this means that a few dozen answered questions are worth more than thousands of synthetic ones about sections nobody asks for.

**What would remove the novelty:** a paper that measures the overlap of sections between training and test on statute benchmarks and removes it, or one that trains a retriever on synthetic and real questions with the target passages matched in one condition and unmatched in the other. If one appears, we keep the four countries, the Bangla data with labels printed by advocates, the confirmatory test and the harm on unseen Acts, and we present the shared part as a replication.

## Part 1. Answered questions, sections and wording

"Read" says how much of the paper was checked. Do not cite a detail from a partly read paper without opening it.

| Study | What it shows | What it does not do | Read |
|---|---|---|---|
| [Kucia and Gawlik, CIKM 2026](https://arxiv.org/abs/2609.14579). **Closest on demand.** | 322 real questions to a university system use 53 sources, and 1,851 synthetic ones use 165. Always returning the five most requested pages scores 0.545 on the real questions, the same as their dense retriever, and 0.233 on the synthetic ones. | Compares test sets only. Trains nothing, and does not separate topic from wording. | Full |
| [Ontario tenancy law, 2026](https://arxiv.org/abs/2606.20359). **Closest on unseen sections.** | 27 real tenant questions concentrate on a few provisions. A synthetic test slice covers provisions that were not seen in training. | One small area of law. No comparison of the same question with and without its section in training. | Data, method and result sections |
| [Lewis et al., EACL 2021](https://arxiv.org/abs/2008.02637) | Much of open-domain QA performance comes from repeated questions and answers: 60% to 70% of the test answers occur in training, and 30% of the test questions have a near-duplicate there. A nearest-neighbour model is competitive. | Question answering, not statutes. It compares groups of test questions and does not remove training data. In our collections the sections repeat, while near copies of a question are rare outside BSARD. | Abstract |
| [Zhan et al., CIKM 2022](https://arxiv.org/abs/2204.11447) | Test sets overlap with training data in entities, intent and labels. Models differ once the overlap is removed. | General web search, large training sets. | Sections 1 to 3 |
| [G-DSR, EACL 2023](https://aclanthology.org/2023.eacl-main.203), [CuSINeS, LREC-COLING 2024](https://arxiv.org/abs/2404.00590), [QABISAR, COLING 2025](https://arxiv.org/abs/2412.00934) | Trained retrievers for BSARD, with a graph of the statutes, harder negatives or a graph of questions and articles. Their best scores are the ones we compare with. | No nearest-question or fixed-list baseline, and no analysis by whether a section occurred in training. | Method, tables and metric definitions |
| [STARD, 2024](https://arxiv.org/abs/2406.15313), [GCSR, 2026](https://arxiv.org/abs/2607.11109) | Real Chinese questions, and trained dense and generative retrievers for them. A retriever trained on real questions is much better than one trained on GPT-4 questions. The STARD authors explain this by a learned ability "to interpret life issues as legal facts". | The same. On their questions almost all of our adapter's gain needs the same section in training, which is a simpler explanation. We have not tested it on their trained model. | Data, method, tables and appendix H |
| [BSARD, ACL 2022](https://arxiv.org/abs/2108.11792), [LLeQA, AAAI 2024](https://arxiv.org/abs/2309.17050) | Citizen questions use few laws. About 80% of the relevant BSARD articles come from a few codes, and nearly half of those in LLeQA come from five statutes. | Jurists first merge the most frequent questions on an issue into one "model question". So these sets hide how often each issue is asked, which fits the low score of the fixed list on BSARD (0.032). | Data and method sections |
| [ILSIC, Findings of EACL 2026](https://arxiv.org/abs/2602.00881) | Rewriting court facts as lay questions with GPT-4o-mini did not improve on the court facts. The authors conclude that the rewrites miss lay language. They also report lower scores on rare statutes. | The rewrites cite the statutes of court cases, not those of forum questions. The two causes are not separated. We use their data to do it. | Full |
| [Tamber et al., 2025](https://arxiv.org/abs/2502.19712) | Synthetic queries train a retriever about as well as human ones when generated from the same MS MARCO passages. | Passages are always the same, so the choice of passages cannot show an effect. | Sections 3 and 4 |
| [Valentini et al., Findings of EMNLP 2026](https://arxiv.org/abs/2606.02814) | Trained retrievers carry a preference for certain documents that does not depend on the question and comes from the training labels. Relevant documents that lack it are harder to find. | Studies general retrievers after training. No comparison of real and synthetic questions, and no use of the preference to help a small domain. | Sections 1, 2 and 7 |
| [DUQGen, NAACL 2024](https://arxiv.org/abs/2404.02489), [UnIte, Findings of ACL 2026](https://arxiv.org/abs/2604.25142) | Which documents receive synthetic queries matters. They choose documents by diversity or by model uncertainty. | They do not use what people ask. Our result suggests that this is the better guide. | Abstracts |
| [QBR, 2025](https://arxiv.org/abs/2505.04883) | A bank of questions written for legal texts helps lay people find the right passage and gives training pairs for the encoder. | The questions are made from the documents, not taken from people who asked. | Abstract |
| [ERA, EMNLP 2026](https://arxiv.org/abs/2604.03403), [Adapted Dense Retrieval, 2023](https://arxiv.org/abs/2310.05380), [Chroma report](https://research.trychroma.com/embedding-adapters), [Kernel Affine Hull Machines, 2026](https://arxiv.org/abs/2605.02950) | Small adapters on top of frozen embeddings work with few labels. The last one uses kernels and Austrian law, to replace the question encoder. | So the adapter is **not** our contribution. They do not ask when answered questions help or harm. | Abstracts |
| [Jiang et al., 2022](https://arxiv.org/abs/2208.05663) | Popular products deserve extra vectors built from past queries. | Shopping search with large click logs. | Introduction |
| [Polish surrogate retrieval, 2026](https://arxiv.org/abs/2608.30929) | LLM annotations attached to articles help on Polish bar exam questions. | Exam questions, not citizens. Annotations are written by a model, not taken from answered questions. | Abstract |

## Part 2. Studies that change the question

This table was made for the paired wording study of plan version 2. It still supports the related work section. None of the papers holds a citizen's question fixed, adds only the legal issue, and compares the result with a wrong issue.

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

- First Bangla legal benchmark, first system that searches Acts and then sections, or first query rewriting for lay legal questions. All exist.
- First fixed-list baseline, first adapter, or first report that real questions concentrate on few topics. All exist.
- First to notice overlap between training and test. Lewis et al. and Zhan et al. did, for other tasks.
- That we beat every published retriever. The adapter is better near the top of the list on BSARD and STARD, and not better at depth.
- That wording does not matter. With 2,000 training pairs its effect on ILSIC is +0.104, close to that of the sections.
- That demand in our 480 questions equals demand among citizens. They come from newspapers and one legal website, and our own labels are more concentrated than the sections advocates cite.
- That citizens "ask badly". Their story carries signal, and removing it lowers retrieval.
- That a model "does not know Bangla" because of who built it. Bangla exam questions reach 66.7% Hit@10 on English-only law with the same encoder. The decision not to test Nemotron stands for another reason: a different encoder or reranker does not add the missing information.

## Search record

Searches on 25 December 2026 covered lay statute retrieval, issue extraction, long queries in dense retrieval, Bangla legal benchmarks, synthetic against human training queries, choice of documents for synthetic queries, popularity and document priors in dense retrieval, train and test overlap, seen and unseen articles in statute retrieval, nearest-question baselines, kernel adapters for frozen encoders, and reuse of answered legal questions. They were keyword searches, not a systematic review.

Still to check: papers that cite Kucia and Gawlik, ILSIC, Tamber et al., G-DSR or STARD; the JURIX, ICAIL and NLLP 2026 proceedings; the COLIEE statute retrieval papers; and the BLP 2025 proceedings.
