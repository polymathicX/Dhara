"""Compare the returned EmbeddingGemma 2 run against saved legacy baselines."""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RETURNED = ROOT / "results/embeddinggemma2_standalone_results_v1"


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    spec = importlib.util.spec_from_file_location("benchmark", ROOT / "scripts/78_unified_benchmark.py")
    benchmark = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(benchmark)
    manifest = load(RETURNED / "embeddinggemma2_index_manifest.json")
    for name in ("corpus_v1.jsonl", "probe_questions_v2.jsonl"):
        assert hashlib.sha256((ROOT / "data/processed" / name).read_bytes()).hexdigest() == manifest["inputs_sha256"][name]
    # The standalone notebook projects only the fields used for abstention.
    gold = benchmark.read_jsonl(ROOT / "data/processed/gold_verified_v3.jsonl")
    projected = "".join(json.dumps({key: row[key] for key in ("qid", "question_bn", "answerable")},
                                   ensure_ascii=False) + "\n" for row in gold)
    assert hashlib.sha256(projected.encode("utf-8")).hexdigest() == manifest["inputs_sha256"]["gold_verified_v3.jsonl"]

    new = load(RETURNED / "results/runs/embeddinggemma2_standalone_v1.json")
    old = load(ROOT / "results/runs/unified_benchmark_v1.json")
    control = load(ROOT / "results/runs/cpu_preflight_20261217.json")
    assert new["populations"] == old["populations"]
    assert old["aggregates"]["zeroshot"] == control["aggregates"]["zeroshot"]
    systems = {"gemma2": new["per_query"]["gemma2"], **old["per_query"]}
    rows = {name: {r["qid"]: r for r in values} for name, values in systems.items()}
    qids = list(rows["gemma2"])
    assert len(qids) == 480 and all(set(r) == set(qids) for r in rows.values())
    assert all(rows[name][q]["lang_tag"] == rows["gemma2"][q]["lang_tag"] for name in rows for q in qids)
    dev = {r["qid"] for r in benchmark.read_jsonl(ROOT / "data/processed/dev_retrieval_v4.jsonl")}
    test = {r["qid"] for r in benchmark.read_jsonl(ROOT / "data/processed/test_retrieval_v4.jsonl")}
    populations = {"all480": set(qids), "dev36": dev, "test36": test, "heldout72": dev | test}
    metrics = ("R@1", "R@10", "R@100", "nDCG@10", "Recall@10", "ActR@10")
    vectors = {name: {q: benchmark.query_vector(r, name) for q, r in values.items()} for name, values in rows.items()}
    rng = np.random.default_rng(0)
    comparisons, coverage = [], []
    for pop, ids in populations.items():
        for language in ("all", "english", "bengali", "mixed"):
            members = [q for q in qids if q in ids and (language == "all" or rows["gemma2"][q]["lang_tag"] == language)]
            if not members:
                continue
            for base in ("zeroshot", "acttitle", "zeroshot_v6tpl", "v6", "bm25"):
                if base == "v6" and pop == "all480":
                    continue
                for metric in metrics:
                    a = np.array([vectors["gemma2"][q][metric] for q in members])
                    b = np.array([vectors[base][q][metric] for q in members])
                    delta = a - b
                    ci = [None, None]
                    if len(members) >= 10:
                        draws = rng.integers(0, len(members), size=(10000, len(members)))
                        ci = np.percentile(delta[draws].mean(axis=1), [2.5, 97.5]).tolist()
                    comparisons.append({"population": pop, "language": language, "n": len(members),
                                        "baseline": base, "metric": metric, "gemma2": float(a.mean()),
                                        "baseline_value": float(b.mean()), "delta": float(delta.mean()),
                                        "ci_lo": ci[0], "ci_hi": ci[1], "wins": int((delta > 0).sum()),
                                        "losses": int((delta < 0).sum())})
                if base in ("zeroshot", "acttitle"):
                    for metric in ("R@10", "R@100"):
                        a = np.array([vectors["gemma2"][q][metric] > 0 for q in members])
                        b = np.array([vectors[base][q][metric] > 0 for q in members])
                        coverage.append({"population": pop, "language": language, "n": len(members),
                                         "baseline": base, "metric": metric, "both": int((a & b).sum()),
                                         "gemma_only": int((a & ~b).sum()), "baseline_only": int((~a & b).sum()),
                                         "neither": int((~a & ~b).sum()), "oracle_union": float((a | b).mean())})

    out = ROOT / "results/tables/embeddinggemma2_paired_v1.csv"
    with out.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(comparisons[0]))
        writer.writeheader()
        writer.writerows(comparisons)
    report = ROOT / "results/runs/embeddinggemma2_paired_v1.json"
    with report.open("x", encoding="utf-8") as stream:
        json.dump({"built_by": "scripts/82_compare_embeddinggemma2.py", "comparisons": comparisons,
                   "coverage": coverage, "manifest": manifest,
                   "notes": "Exploratory legacy labels; naive paired query bootstrap, no multiplicity correction. Union is an oracle coverage bound, not fused ranking performance."}, stream, indent=2)
    print("Saved", out, report)
    for r in comparisons:
        if r["baseline"] == "zeroshot" and r["population"] in ("all480", "heldout72") and r["language"] in ("all", "english", "bengali", "mixed") and r["metric"] in ("R@1", "R@10", "nDCG@10", "R@100"):
            print(r)
    for r in coverage:
        if r["population"] == "all480" and r["language"] == "all":
            print(r)


if __name__ == "__main__":
    main()
