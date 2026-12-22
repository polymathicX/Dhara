"""Verify the returned hybrid run and quantify paired changes on legacy labels."""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/hybrid_rerank_v1_qwen_results"


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    spec = importlib.util.spec_from_file_location("benchmark", ROOT / "scripts/78_unified_benchmark.py")
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    report = load(RUN / "results.json")
    config = load(RUN / "manifest.json")
    assert config == report["config"]
    data = ROOT / "data/processed"
    assert all(digest(data / name) == value for name, value in config["input_sha256"].items())
    assert digest(ROOT / "results/runs/bge_acttitle_candidates_v1.json") == config["bge_cache_sha256"]
    probes = bench.read_jsonl(data / "probe_questions_v2.jsonl")
    qids = [p["qid"] for p in probes]
    gold = {p["qid"]: set(p["gold_provision_ids"]) for p in probes}
    corpus = bench.Corpus(data / "corpus_v1.jsonl")
    systems = {name: {r["qid"]: r for r in rows} for name, rows in report["per_query"].items()}
    assert all(len(rows) == len(qids) and set(rows) == set(qids) for rows in systems.values())
    scores = {r["qid"]: r for r in report["reranker_scores"]}
    coverage = {r["qid"]: r for r in report["coverage"]}
    assert set(scores) == set(coverage) == set(qids)
    for qid in qids:
        row = scores[qid]
        raw = np.asarray(row["scores"])
        candidates = [corpus.prov[c] for c in row["candidates"]]
        assert len(set(candidates)) == len(candidates) == len(raw) == config["depth"]
        assert np.isfinite(raw).all()
        reranked = [candidates[i] for i in np.argsort(-raw, kind="stable")]
        assert systems["rrf"][qid]["retrieved_provisions"] == candidates[:20]
        assert systems["rrf_qwen"][qid]["retrieved_provisions"] == reranked[:20]
        assert coverage[qid]["shortlist_hit"] == bool(gold[qid] & set(candidates))
        assert systems["rrf"][qid]["ndcg10"] == round(bench.ndcg_at(candidates, gold[qid]), 4)
        assert systems["rrf_qwen"][qid]["ndcg10"] == round(bench.ndcg_at(reranked, gold[qid]), 4)
        assert bench.query_vector(systems["rrf"][qid], "rrf")["R@50"] == coverage[qid]["shortlist_hit"]
        assert bench.query_vector(systems["rrf_qwen"][qid], "rrf_qwen")["R@50"] == coverage[qid]["shortlist_hit"]

    dev = {r["qid"] for r in bench.read_jsonl(data / "dev_retrieval_v4.jsonl")}
    test = {r["qid"] for r in bench.read_jsonl(data / "test_retrieval_v4.jsonl")}
    pops = {"all480": set(qids), "dev36": dev, "test36": test, "heldout72": dev | test}
    vectors = {name: {q: bench.query_vector(r, name) for q, r in rows.items()} for name, rows in systems.items()}
    rng = np.random.default_rng(0)
    pairs = [("rrf", "bge_acttitle"), ("rrf", "gemma2"), ("rrf_qwen", "rrf")]
    metrics = ("R@1", "R@10", "R@50", "R@100", "nDCG@10", "Recall@10", "ActR@10")
    comparisons, coverage_summary = [], []
    for pop, ids in pops.items():
        for tag in ("all", "english", "bengali", "mixed"):
            members = [q for q in qids if q in ids and (tag == "all" or systems["rrf"][q]["lang_tag"] == tag)]
            if not members:
                continue
            n = len(members)
            draws = rng.integers(0, n, size=(10000, n)) if n >= 10 else None
            coverage_summary.append({"population": pop, "language": tag, "n": n,
                                     "union_hits": sum(coverage[q]["union_hit"] for q in members),
                                     "shortlist_hits": sum(coverage[q]["shortlist_hit"] for q in members),
                                     "mean_union_size": float(np.mean([coverage[q]["union_size"] for q in members]))})
            for first, second in pairs:
                for metric in metrics:
                    a = np.array([vectors[first][q][metric] for q in members])
                    b = np.array([vectors[second][q][metric] for q in members])
                    delta = a - b
                    lo, hi = np.percentile(delta[draws].mean(axis=1), [2.5, 97.5]).tolist() if draws is not None else (None, None)
                    comparisons.append({"population": pop, "language": tag, "n": n, "system": first,
                                        "control": second, "metric": metric, "value": float(a.mean()),
                                        "control_value": float(b.mean()), "delta": float(delta.mean()),
                                        "ci_lo": lo, "ci_hi": hi, "wins": int((delta > 0).sum()),
                                        "losses": int((delta < 0).sum())})
    out = ROOT / "results/tables/hybrid_rerank_paired_v1.csv"
    with out.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(comparisons[0]))
        writer.writeheader()
        writer.writerows(comparisons)
    summary = ROOT / "results/runs/hybrid_rerank_analysis_v1.json"
    with summary.open("x", encoding="utf-8") as stream:
        json.dump({"built_by": "scripts/84_analyze_hybrid_rerank.py", "source": str(RUN.relative_to(ROOT)),
                   "config_verified": True, "query_count": len(qids),
                   "finite_reranker_scores": sum(len(r["scores"]) for r in scores.values()),
                   "coverage": coverage_summary, "comparisons": comparisons,
                   "notes": "Exploratory legacy labels. Paired query bootstrap, no multiplicity correction."}, stream, indent=2)
    for row in comparisons:
        if row["population"] in ("all480", "heldout72", "dev36") and row["language"] == "all" and row["metric"] in ("R@1", "R@10", "nDCG@10", "Recall@10"):
            print(row)
    for row in coverage_summary:
        if row["language"] == "all":
            print(row)


if __name__ == "__main__":
    main()
