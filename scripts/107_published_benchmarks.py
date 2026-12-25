"""The adapter against published supervised retrievers, with the splits and metrics of their papers.

    python scripts/103_answered_before.py --fetch --encode              # once, texts and vectors
    python scripts/107_published_benchmarks.py --run-id <new_id>        # ~2 min on a CPU

BSARD (Belgian French): 886 training and 222 test questions, the official split. G-DSR trains
on 709 of the 886 and keeps 177 for validation, so a row with 709 is included.
STARD (Chinese): five random folds over all 1,543 questions. The folds of the paper are not
published, so ours differ from them.

Our encoder is multilingual-e5-small unless --model says otherwise, and it stays frozen.
Ridge, width, vote and the number of neighbours are chosen inside the training questions, as
in scripts/103. No test question was used to choose anything.

Two checks ask whether BSARD is only a matter of repeated questions. For every test question
we remove all training questions whose cosine with it is at least 0.95, or at least 0.91,
and fit again without them.

The published numbers are copied by hand from the papers named next to them.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dhara.adapter import AnsweredQuestionAdapter, question_blind_scores  # noqa: E402
from dhara.provision_eval import cluster_interval  # noqa: E402

BSARD_METRICS = ("R@100", "R@200", "R@500", "MAP", "MRP")
STARD_METRICS = ("R@5", "R@10", "R@20", "R@30", "R@50", "R@100", "R@200", "MRR@3", "MRR@5", "MRR@10")
EACL23, LREC24, COLING25, EMNLP24 = ("https://aclanthology.org/2023.eacl-main.203", "https://arxiv.org/abs/2404.00590",
                                     "https://arxiv.org/abs/2412.00934", "https://arxiv.org/abs/2406.15313")
PUBLISHED = {
    "bsard": [
        ("BM25", f"{EACL23}, Table 2", (49.3, 57.3, 63.0, 16.8, 13.6)),
        ("DPR, first trained on French QA", f"{EACL23}, Table 2", (77.9, 81.3, 88.2, 45.4, 39.1)),
        ("G-DSR, dense retriever with a graph network", f"{EACL23}, Table 2", (84.3, 90.4, 93.1, 47.1, 40.2)),
        ("CuSINeS, best row", f"{LREC24}, Table 1", (84.9, 89.6, 93.3, 46.2, 36.2)),
        ("QABISAR", f"{COLING25}, Table 1", (83.7, 87.9, 91.3, 43.1, 35.6)),
    ],
    "stard": [
        ("BM25", f"{EMNLP24}, Table 3", (33.49, 39.43, 45.04, 47.73, 52.40, 64.93, 70.35, 31.76, 32.51, 33.69)),
        ("Dense-GPT4, trained on GPT-4 questions", f"{EMNLP24}, Table 3", (43.82, 51.74, 59.61, 64.71, 68.10, 79.84, 85.21, 38.42, 39.48, 41.06)),
        ("Dense-STARD, fine-tuned, five folds", f"{EMNLP24}, Table 3", (52.06, 60.61, 70.64, 74.85, 81.07, 90.65, 95.31, 43.72, 45.43, 47.24)),
    ],
}


def import_script(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ranking_metrics(scores: np.ndarray, gold: list[np.ndarray], names: tuple[str, ...]) -> dict[str, np.ndarray]:
    """Recall, average precision over the whole ranking, R-precision and reciprocal rank, per question."""
    out = {name: np.zeros(len(gold)) for name in names}
    for i, (row, g) in enumerate(zip(scores, gold)):
        ranks = np.sort([(row > row[p]).sum() + 1 for p in g])
        for name in names:
            kind, _, cutoff = name.partition("@")
            if kind == "R":
                out[name][i] = (ranks <= int(cutoff)).mean()
            elif kind == "MRR":
                out[name][i] = 1 / ranks[0] if ranks[0] <= int(cutoff) else 0
            elif name == "MAP":
                out[name][i] = (np.arange(1, len(ranks) + 1) / ranks).mean()
            elif name == "MRP":
                out[name][i] = (ranks <= len(ranks)).mean()
    return out


def systems_on_split(benchmark: str, k: int, model: str) -> tuple[np.ndarray, dict, dict]:
    """All systems trained on the training part of split k, scored on its test part."""
    shared = import_script("answered_before", "103_answered_before.py")
    splits = import_script("question_blind", "98_question_blind_control.py").load()
    d = shared.load(benchmark, splits, shared.vector_dir(model))
    names = BSARD_METRICS if benchmark == "bsard" else STARD_METRICS
    index, target, q, (train, test) = d["index"], d["index"].centroids(), d["q"], d["splits"][k]
    gold = [d["gold"][i] for i in test]
    settings, neighbours = shared.choose(d, target, train), shared.choose_neighbours(d, train)

    def adapted(rows: np.ndarray, queries: np.ndarray) -> np.ndarray:
        adapter = AnsweredQuestionAdapter.fit(q[rows], [d["gold"][i] for i in rows], target, *settings)
        return index.scores(adapter.transform(queries), adapter.votes(queries))

    blind = question_blind_scores([d["gold"][i] for i in train], len(index.names))
    out = {
        "frozen encoder": ranking_metrics(index.scores(q[test]), gold, names),
        "fixed list of common sections": ranking_metrics(np.tile(blind, (len(test), 1)), gold, names),
        "vote of the nearest training questions": ranking_metrics(shared.nearest_scores(d, train, q[test], neighbours), gold, names),
        "adapter": ranking_metrics(adapted(train, q[test]), gold, names),
    }
    if benchmark == "bsard":
        draws = [ranking_metrics(adapted(np.random.default_rng(draw).permutation(train)[:709], q[test]), gold, names) for draw in range(5)]
        out["adapter, 709 training questions"] = {m: np.mean([x[m] for x in draws], axis=0) for m in names}
        similarity = q[test] @ q[train].T
        for cut in (0.95, 0.91):
            keep = [train[row < cut] for row in similarity]
            parts = [ranking_metrics(adapted(rows, q[[t]]), [g], names) for rows, t, g in zip(keep, test, gold)]
            out[f"adapter, training questions with cosine >= {cut} removed"] = {m: np.concatenate([x[m] for x in parts]) for m in names} | {
                "removed": np.array([len(train) - len(rows) for rows in keep])}
    return test, out, {"ridge, width, vote": settings, "neighbours": neighbours}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--model", default="intfloat/multilingual-e5-small", help="encoded beforehand with scripts/103 --encode --model")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    out_path = Path("results/runs") / f"{args.run_id}.json"
    if out_path.exists():
        raise FileExistsError(f"Frozen output exists: {out_path}. Choose a new --run-id.")
    started, results, per_query = time.time(), {}, {}
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = {"bsard": [pool.submit(systems_on_split, "bsard", 0, args.model)], "stard": [pool.submit(systems_on_split, "stard", k, args.model) for k in range(5)]}
    for benchmark, parts in jobs.items():
        parts = [part.result() for part in parts]
        names = BSARD_METRICS if benchmark == "bsard" else STARD_METRICS
        test = np.concatenate([t for t, _, _ in parts])
        scores = {system: {m: np.concatenate([out[system][m] for _, out, _ in parts]) for m in values} for system, values in parts[0][1].items()}
        ids = test.tolist()
        results[benchmark] = {"questions": len(ids), "settings_per_split": [s for _, _, s in parts],
                              "published": [{"system": name, "source": source, **dict(zip(names, (round(x / 100, 4) for x in values)))} for name, source, values in PUBLISHED[benchmark]],
                              "ours": {system: {m: cluster_interval(v[m], ids) for m in names} for system, v in scores.items()}}
        for system, v in scores.items():
            if "removed" in v:
                results[benchmark]["ours"][system] |= {"share_of_test_questions_affected": round(float((v["removed"] > 0).mean()), 4), "training_questions_removed_on_average": round(float(v["removed"].mean()), 1)}
        per_query[benchmark] = [{"id": i, **{system: [round(float(v[m][j]), 4) for m in names] for system, v in scores.items()}} for j, i in enumerate(ids)]
        print(f"\n{benchmark}: {len(ids)} questions, settings {[s for _, _, s in parts]}\n   {'':62s}" + "".join(f"{m:>8s}" for m in names))
        for name, _, values in PUBLISHED[benchmark]:
            print(f"   published: {name:51s}" + "".join(f"{x:8.1f}" for x in values))
        for system, v in scores.items():
            print(f"   ours: {system:56s}" + "".join(f"{100 * v[m].mean():8.1f}" for m in names))
    out_path.write_text(json.dumps({
        "run_id": args.run_id, "script": "scripts/107_published_benchmarks.py", "status": "exploratory", "encoder": f"{args.model}, frozen",
        "interval": "95% percentile bootstrap over questions, 10,000 samples", "results": results,
        "per_query": {b: {"columns": BSARD_METRICS if b == "bsard" else STARD_METRICS, "rows": rows} for b, rows in per_query.items()}, "seconds": round(time.time() - started),
    }, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    print(f"\nwrote {out_path} after {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
