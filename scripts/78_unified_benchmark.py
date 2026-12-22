"""Score every retrieval system on one frozen question population, with paper metrics.

    python scripts/78_unified_benchmark.py \
        --system zeroshot=models/index_bge_m3_zeroshot_v1 \
        --system v6=models/index_bge_m3_finetuned_v6 \
        --system bm25 \
        --compare v6:zeroshot --run-id unified_benchmark_v1

Roadmap items 1.1, 1.7 and 3.7 (docs/research/archive/ROADMAP.md). The course
numbers were computed on three different question populations (552 unverified
probes, 480 verified probes, a 36-question test split), with one metric
(first-hit recall at section level). A paper needs every row of the main table on
the same questions, and needs more than one view of "correct" because 305 of the
answerable gold rows name two or three relevant provisions:

- `rank_sec`  first gold provision's rank in the provision-deduplicated list
               (identical to scripts/13, so old and new numbers agree)
- `rank_act`  first gold Act's rank in the Act-deduplicated list. "Right Act,
               wrong section" is a useful answer for a citizen and a separate
               error class for the paper
- `ndcg10`    binary-relevance nDCG@10 over all gold provisions
- `recall10`  fraction of the gold provisions found in the top 10 (true recall,
               not hit rate)

Populations are computed per question and every aggregate is reported on each:

- `all480`    all 480 answerable adjudicated questions (probe_questions_v2)
- `heldout72` the v4 dev+test questions: the only ones no trained system in this
               repo has seen, as a question or through its gold provision
- `test36`    the v4 test split the course headline was measured on
- `unseen_v6` the 480 minus v6's 408 human training questions (== heldout72,
               asserted), kept explicit so the v6 row cannot be read on all480

Comparisons are paired bootstraps (10,000 resamples, seed 0) on the per-query
difference, for every metric, on every population where both systems are clean.

Abstention (roadmap 3.7): where an index carries `unanswerable_query.npy`, the
top-1 cosine of the 480 answerable and 72 unanswerable questions gives an AUROC
for "is there an answer at all" and a risk-coverage curve for top-1 section
accuracy (an answered unanswerable question counts as an error).

metrics.py is not edited (it belongs to role C); the functions here are the
multi-relevance extensions it does not have, and `rank_sec` is checked against
metrics.first_hit so the two cannot silently diverge.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from dhara.metrics import first_hit  # noqa: E402

CORPUS = pathlib.Path("data/processed/corpus_v1.jsonl")
PROBES = pathlib.Path("data/processed/probe_questions_v2.jsonl")
DEV = pathlib.Path("data/processed/dev_retrieval_v4.jsonl")
TEST = pathlib.Path("data/processed/test_retrieval_v4.jsonl")
TRAIN_V6 = pathlib.Path("data/processed/train_retrieval_v6.jsonl")
TRAIN_ANCHOR = pathlib.Path("data/processed/train_anchor_v1.jsonl")
DEPTH = 200
CUTOFFS = (1, 5, 10, 20, 50, 100)
B = 10_000

# Which populations a system may be reported on. A system trained on human
# questions is only clean on questions it never saw.
TRAINED_ON_HUMAN = {"v6", "finetuned_v6", "bge_m3_finetuned_v6"}


def read_jsonl(path: pathlib.Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def dedup(seq):
    seen = set()
    for x in seq:
        if x not in seen:
            seen.add(x)
            yield x


def first_rank(ranked, gold: set) -> int | None:
    for i, x in enumerate(ranked, 1):
        if x in gold:
            return i
    return None


def ndcg_at(ranked, gold: set, k: int = 10) -> float:
    dcg = sum(1.0 / math.log2(i + 1) for i, x in enumerate(ranked[:k], 1) if x in gold)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(gold), k) + 1))
    return dcg / idcg if idcg else 0.0


def auroc(pos: list[float], neg: list[float]) -> float:
    """P(score of a random answerable > score of a random unanswerable)."""
    pos_a, neg_a = np.array(pos), np.array(neg)
    greater = (pos_a[:, None] > neg_a[None, :]).sum()
    ties = (pos_a[:, None] == neg_a[None, :]).sum()
    return float((greater + 0.5 * ties) / (len(pos_a) * len(neg_a)))


def risk_coverage(scores: list[float], correct: list[int]) -> dict:
    order = np.argsort(-np.array(scores))
    c = np.array(correct)[order]
    n = len(c)
    cov = np.arange(1, n + 1) / n
    risk = 1 - np.cumsum(c) / np.arange(1, n + 1)
    points = {}
    for target in (0.2, 0.4, 0.6, 0.8, 1.0):
        i = max(0, int(round(target * n)) - 1)
        points[f"acc@cov{target:.1f}"] = round(float(1 - risk[i]), 4)
    return {"aurc": round(float(risk.mean()), 4), **points, "coverage_grid": cov[::10].round(3).tolist(),
            "risk_grid": risk[::10].round(4).tolist()}


class Corpus:
    def __init__(self, path: pathlib.Path):
        self.prov, self.act = {}, {}
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    self.prov[r["chunk_id"]] = r["provision_id"]
                    self.act[r["provision_id"]] = r["act_id"]


def dense_rankings(index: pathlib.Path, query_file: str) -> tuple[list[list[str]], list[float], np.ndarray, list[str]]:
    emb = np.load(index / "embeddings.npy").astype(np.float32)
    chunk_ids = json.loads((index / "chunk_ids.json").read_text(encoding="utf-8"))
    q = np.load(index / query_file).astype(np.float32)
    scores = q @ emb.T
    out, tops = [], []
    for row in scores:
        top = np.argpartition(row, -DEPTH)[-DEPTH:]
        top = top[np.argsort(row[top])[::-1]]
        out.append([chunk_ids[j] for j in top])
        tops.append(float(row[top[0]]))
    return out, tops, emb, chunk_ids


def bm25_rankings(probes: list[dict], k1: float, b: float) -> list[list[str]]:
    from dhara import schema
    from dhara.retrievers.bm25 import BM25Retriever

    r = BM25Retriever(k1=k1, b=b)
    r.index(list(schema.read_jsonl(CORPUS)))
    return [[cid for cid, _ in r.search(p["question_bn"], k=DEPTH)] for p in probes]


def score_queries(rankings, probes, corpus: Corpus) -> list[dict]:
    rows = []
    for ranked_chunks, p in zip(rankings, probes):
        gold = set(p["gold_provision_ids"])
        gold_acts = {corpus.act[g] for g in gold if g in corpus.act}
        provs = list(dedup(corpus.prov[c] for c in ranked_chunks))
        acts = list(dedup(corpus.act[x] for x in provs))
        rank_sec = first_rank(provs, gold)
        assert rank_sec == first_hit((corpus.prov[c] for c in ranked_chunks), gold)
        rows.append({
            "qid": p["qid"],
            "lang_tag": p["lang_tag"],
            "rank_sec": rank_sec,
            "rank_act": first_rank(acts, gold_acts),
            "ndcg10": round(ndcg_at(provs, gold), 4),
            "recall10": round(len(gold & set(provs[:10])) / len(gold), 4),
            "top1_act_right_sec_wrong": int(provs[0] not in gold and acts[0] in gold_acts),
            "retrieved_provisions": provs[:20],
        })
    return rows


def query_vector(row: dict, name: str) -> dict:
    v = {}
    for k in CUTOFFS:
        v[f"R@{k}"] = float(row["rank_sec"] is not None and row["rank_sec"] <= k)
        v[f"ActR@{k}"] = float(row["rank_act"] is not None and row["rank_act"] <= k)
    v["MRR@10"] = 1.0 / row["rank_sec"] if row["rank_sec"] and row["rank_sec"] <= 10 else 0.0
    v["nDCG@10"] = row["ndcg10"]
    v["Recall@10"] = row["recall10"]
    v["ActHit@1_SecMiss"] = float(row["top1_act_right_sec_wrong"])
    return v


METRICS = [f"R@{k}" for k in CUTOFFS] + ["MRR@10", "nDCG@10", "Recall@10"] + \
          [f"ActR@{k}" for k in (1, 5, 10)] + ["ActHit@1_SecMiss"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", action="append", required=True,
                    help="name=index_dir[:query_file], or 'bm25' (k1=0.9 b=0.4, tuned on dev by scripts/26)")
    ap.add_argument("--compare", action="append", default=[], help="a:b paired bootstrap, a minus b")
    ap.add_argument("--run-id", default="unified_benchmark_v1")
    args = ap.parse_args()

    out = pathlib.Path("results/runs") / f"{args.run_id}.json"
    tables = pathlib.Path("results/tables")
    outputs = [out, *(tables / f"{args.run_id}{suffix}.csv" for suffix in ("", "_compare", "_abstention"))]
    for path in outputs:
        if path.exists():
            raise FileExistsError(f"Frozen output exists: {path}. Choose a new --run-id.")

    probes = read_jsonl(PROBES)
    corpus = Corpus(CORPUS)
    qids = [p["qid"] for p in probes]
    heldout = {r["qid"] for r in read_jsonl(DEV)} | {r["qid"] for r in read_jsonl(TEST)}
    test36 = {r["qid"] for r in read_jsonl(TEST)}
    train_v6 = read_jsonl(TRAIN_V6)
    v6_human = {r["qid"] for r in train_v6 if r["label_source"] == "human_adjudicated_provision"}
    unseen_v6 = set(qids) - v6_human
    assert unseen_v6 == heldout, "v6's human training rows and the v4 dev+test split no longer partition the 480"
    v6_prov = {corpus.prov[c] for r in train_v6 for c in r["positive_chunk_ids"] if c in corpus.prov}
    anchor_prov = {g for r in read_jsonl(TRAIN_ANCHOR) for g in r["gold_provision_ids"]}
    gold_seen_v6 = {p["qid"] for p in probes if set(p["gold_provision_ids"]) & v6_prov}
    gold_seen_anchor = {p["qid"] for p in probes if set(p["gold_provision_ids"]) & anchor_prov}
    assert not (gold_seen_v6 & heldout), "a held-out question's gold provision is a v6 training positive"

    pops = {
        "all480": set(qids),
        "heldout72": heldout,
        "test36": test36,
        "all480_gold_prov_unseen_by_anchor": set(qids) - gold_seen_anchor,
    }

    systems, abstention = {}, {}
    for spec in args.system:
        if spec == "bm25":
            name, rankings, tops = "bm25", bm25_rankings(probes, 0.9, 0.4), None
            unans_tops = None
        else:
            name, rest = spec.split("=", 1)
            index, _, qfile = rest.partition(":")
            index = pathlib.Path(index)
            rankings, tops, emb, _ = dense_rankings(index, qfile or "probe_query_v2.npy")
            unans_tops = None
            if (index / "unanswerable_query.npy").exists():
                uq = np.load(index / "unanswerable_query.npy").astype(np.float32)
                unans_tops = (uq @ emb.T).max(axis=1).tolist()
            del emb
        rows = score_queries(rankings, probes, corpus)
        if tops:
            for r, t in zip(rows, tops):
                r["top_score"] = round(t, 5)
        systems[name] = rows
        if unans_tops is not None:
            correct = [int(r["rank_sec"] == 1) for r in rows] + [0] * len(unans_tops)
            abstention[name] = {
                "n_answerable": len(rows), "n_unanswerable": len(unans_tops),
                "auroc_answerable_vs_unanswerable": round(auroc(tops, unans_tops), 4),
                "top1_correct_rate": round(sum(correct) / len(rows), 4),
                "risk_coverage_top1_section": risk_coverage(tops + unans_tops, correct),
                "unanswerable_top_scores": [round(x, 5) for x in unans_tops],
            }
        print(f"scored {name}", flush=True)

    # Aggregates
    agg = {}
    for name, rows in systems.items():
        agg[name] = {}
        for pop, members in pops.items():
            if name in TRAINED_ON_HUMAN and not members <= heldout:
                continue
            vs = [query_vector(r, name) for r in rows if r["qid"] in members]
            agg[name][pop] = {"n": len(vs), **{m: round(float(np.mean([v[m] for v in vs])), 4) for m in METRICS}}
            for tag in ("english", "bengali", "mixed"):
                sub = [query_vector(r, name) for r in rows if r["qid"] in members and r["lang_tag"] == tag]
                if sub:
                    agg[name][f"{pop}|{tag}"] = {"n": len(sub), **{m: round(float(np.mean([v[m] for v in sub])), 4)
                                                                  for m in METRICS}}

    # Paired bootstraps
    rng = np.random.default_rng(0)
    comparisons = []
    for spec in args.compare:
        a, b = spec.split(":")
        ra = {r["qid"]: query_vector(r, a) for r in systems[a]}
        rb = {r["qid"]: query_vector(r, b) for r in systems[b]}
        lang = {p["qid"]: p["lang_tag"] for p in probes}
        for pop, members in pops.items():
            if (a in TRAINED_ON_HUMAN or b in TRAINED_ON_HUMAN) and not members <= heldout:
                continue
            for tag in ("all", "english", "bengali", "mixed"):
                q = [x for x in qids if x in members and (tag == "all" or lang[x] == tag)]
                if len(q) < 10:
                    continue
                idx = rng.integers(0, len(q), size=(B, len(q)))
                for m in ["R@1", "R@5", "R@10", "R@100", "MRR@10", "nDCG@10", "ActR@10"]:
                    d = np.array([ra[x][m] - rb[x][m] for x in q])
                    boots = d[idx].mean(axis=1)
                    lo, hi = np.percentile(boots, [2.5, 97.5])
                    comparisons.append({
                        "a": a, "b": b, "population": pop, "group": tag, "n": len(q), "metric": m,
                        "a_mean": round(float(np.mean([ra[x][m] for x in q])), 4),
                        "b_mean": round(float(np.mean([rb[x][m] for x in q])), 4),
                        "delta": round(float(d.mean()), 4), "ci_lo": round(float(lo), 4),
                        "ci_hi": round(float(hi), 4), "significant": bool(lo > 0 or hi < 0),
                        "wins": int((d > 0).sum()), "losses": int((d < 0).sum()),
                    })

    run = {
        "run_id": args.run_id,
        "built_by": "scripts/78_unified_benchmark.py",
        "probes": str(PROBES), "n": len(probes), "depth": DEPTH,
        "populations": {k: len(v) for k, v in pops.items()},
        "population_notes": {
            "heldout72": "v4 dev+test; no trained system here saw these questions or their gold provisions",
            "gold_seen_by_v6_training_among_all480": len(gold_seen_v6),
            "gold_seen_by_anchor_training_among_all480": len(gold_seen_anchor),
            "trained_on_human_systems_restricted_to_heldout": sorted(TRAINED_ON_HUMAN & set(systems)),
        },
        "systems": list(systems),
        "aggregates": agg,
        "comparisons": comparisons,
        "abstention": abstention,
        "per_query": systems,
    }
    with out.open("x", encoding="utf-8") as fh:
        json.dump(run, fh, ensure_ascii=False, indent=1)

    with (tables / f"{args.run_id}.csv").open("x", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["system", "population", "n"] + METRICS)
        for name, pops_ in agg.items():
            for pop, m in pops_.items():
                w.writerow([name, pop, m["n"]] + [m[k] for k in METRICS])
    with (tables / f"{args.run_id}_compare.csv").open("x", newline="", encoding="utf-8") as fh:
        if comparisons:
            w = csv.DictWriter(fh, fieldnames=list(comparisons[0]))
            w.writeheader()
            w.writerows(comparisons)
    if abstention:
        with (tables / f"{args.run_id}_abstention.csv").open("x", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["system", "auroc", "top1_correct", "aurc", "acc@cov0.2", "acc@cov0.4", "acc@cov0.6",
                        "acc@cov0.8", "acc@cov1.0"])
            for name, a in abstention.items():
                rc = a["risk_coverage_top1_section"]
                w.writerow([name, a["auroc_answerable_vs_unanswerable"], a["top1_correct_rate"], rc["aurc"]] +
                           [rc[f"acc@cov{t:.1f}"] for t in (0.2, 0.4, 0.6, 0.8, 1.0)])

    print(f"wrote {out}")
    for name, pops_ in agg.items():
        for pop in ("all480", "heldout72", "test36"):
            if pop in pops_:
                m = pops_[pop]
                print(f"  {name:18s} {pop:10s} n={m['n']:3d} R@1={m['R@1']:.3f} R@10={m['R@10']:.3f} "
                      f"nDCG@10={m['nDCG@10']:.3f} ActR@10={m['ActR@10']:.3f} R@100={m['R@100']:.3f}")
    for c in comparisons:
        if c["metric"] in ("R@10", "nDCG@10") and c["group"] == "all":
            print(f"  {c['a']} - {c['b']} [{c['population']}] {c['metric']}: {c['delta']:+.3f} "
                  f"[{c['ci_lo']:+.3f}, {c['ci_hi']:+.3f}] {'SIG' if c['significant'] else 'ns'}")


if __name__ == "__main__":
    main()
