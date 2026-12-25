"""Do people just ask the same question twice? Take away the training questions closest to the test question.

    python scripts/109_close_questions_removed.py --run-id <new_id>      # after scripts/103; ~1 min on a CPU

scripts/108 removes questions about the same section. Here the section plays no role: for
every test question we remove the training questions that are closest to it, and fit the
adapter without them.

    overlap_0.5, _0.3, _0.2   all whose text overlaps this much with the test question
    closest_1, closest_5      the one or the five with the most similar vector

The overlap is the Jaccard index of character 5-grams. At 0.5 it finds the same question
with small edits, at 0.3 the same template with another object, and at 0.2 questions that
share a long phrase. It needs no encoder, so the four collections can be compared, although
five characters carry more meaning in Chinese. It misses a question told in other words,
and closest_1 and closest_5 are there for that.

If the gain of answered questions came from repeated questions, it would vanish here.
Settings, folds and the exact removal formula are those of scripts/108.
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
from dhara.adapter import median_distance, similarity, unit  # noqa: E402
from dhara.normalize import light  # noqa: E402
from dhara.provision_eval import cluster_interval  # noqa: E402

BENCHMARKS = ("dhara", "ilsic", "stard", "bsard")
OVERLAPS, CLOSEST = (0.5, 0.3, 0.2), (1, 5)
METRICS = ("hit10", "ndcg10")


def import_script(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def text_overlap(new: list[str], old: list[str], n: int = 5) -> np.ndarray:
    """Jaccard index of the character n-grams of every pair of texts."""
    from sklearn.feature_extraction.text import CountVectorizer

    grams = CountVectorizer(analyzer="char", ngram_range=(n, n), binary=True, dtype=np.float32).fit_transform([light(t).lower() for t in new + old])
    a, b = grams[: len(new)], grams[len(new):]
    both = np.asarray((a @ b.T).todense())
    return both / np.maximum(np.asarray(a.sum(axis=1)) + np.asarray(b.sum(axis=1)).T - both, 1)


def to_remove(overlap: np.ndarray, cosine: np.ndarray) -> dict[str, np.ndarray]:
    """For every condition, which training question (column) is taken away for which test question (row)."""
    place = np.argsort(np.argsort(-cosine, axis=1, kind="stable"), axis=1, kind="stable")
    return {"all": np.zeros(overlap.shape, dtype=bool), **{f"overlap_{t}": overlap >= t for t in OVERLAPS}, **{f"closest_{n}": place < n for n in CLOSEST}}


def question_texts(benchmark: str, shared, splits: dict) -> list[str]:
    """Texts in the row order of `load` in scripts/103."""
    if benchmark == "dhara":
        study = import_script("adapter_study", "100_answered_question_adapter.py")
        return [p["question_bn"] for p in study.read_jsonl(study.PROBES)]
    known = shared.texts()[benchmark]["questions"]
    if benchmark == "ilsic":
        return list(known.values())
    return [known[qid] for qid, _ in splits[benchmark]["train"] + splits[benchmark]["test"]]


def run_one(benchmark: str, settings: list, vectors_in: str) -> tuple[dict, dict]:
    shared, removal = import_script("answered_before", "103_answered_before.py"), import_script("removal", "108_same_section_removed.py")
    splits = import_script("question_blind", "98_question_blind_control.py").load()
    d = shared.load(benchmark, splits, Path(vectors_in))
    texts, index, q = question_texts(benchmark, shared, splits), d["index"], d["q"].astype(np.float64)
    if len(texts) != len(q):
        raise ValueError(f"{benchmark}: {len(texts)} texts but {len(q)} vectors")
    target, names = index.centroids(), list(to_remove(np.zeros((1, 9)), np.zeros((1, 9))))
    scores = {f"{c}/{m}": np.zeros(len(q)) for c in ("frozen", *names) for m in METRICS}
    removed, same = {c: np.zeros(len(q), dtype=int) for c in names}, {c: np.zeros(len(q), dtype=int) for c in names}
    closest = np.zeros(len(q))
    for (train, test), (ridge, width, vote) in zip(d["splits"], settings):
        gold = [d["gold"][t] for t in test]
        answered = np.unique(np.concatenate([d["gold"][i] for i in train]))
        answers, wanted = (np.stack([np.isin(answered, d["gold"][i]) for i in rows]).astype(np.float64) for rows in (train, test))
        moves = unit(np.stack([target[d["gold"][i]].astype(np.float64).mean(axis=0) for i in train])) - q[train]
        scale = width * median_distance(q[train])
        inverse = np.linalg.inv(similarity(q[train], q[train], scale) + ridge * np.eye(len(train)))
        k = similarity(q[test], q[train], scale)
        overlap, shares_a_section = text_overlap([texts[t] for t in test], [texts[i] for i in train]), wanted @ answers.T > 0
        closest[test] = overlap.max(axis=1)
        frozen, full = index.evaluate(q[test], gold), k @ inverse
        for m in METRICS:
            scores[f"frozen/{m}"][test] = frozen[m]
        for c, gone in to_remove(overlap, q[test] @ q[train].T).items():
            a = full.copy()
            for i in np.flatnonzero(gone.any(axis=1)):
                a[i] = removal.weights_without(inverse, k[i], np.flatnonzero(gone[i]))
            removed[c][test], same[c][test] = gone.sum(axis=1), (gone & shares_a_section).sum(axis=1)
            part = index.evaluate(unit(q[test] + a @ moves), gold, (answered, vote * np.maximum(0, a @ answers).astype(np.float32)))
            for m in METRICS:
                scores[f"{c}/{m}"][test] = part[m]
    tested = np.concatenate([test for _, test in d["splits"]])
    groups = [d["groups"][i] for i in tested]
    report = {"test_questions": len(tested), "median_overlap_with_the_closest_training_question": round(float(np.median(closest[tested])), 4),
              "frozen": {m: cluster_interval(scores[f"frozen/{m}"][tested], groups) for m in METRICS}}
    for c in names:
        report[c] = {"share_of_test_questions_affected": round(float((removed[c][tested] > 0).mean()), 4), "removed": int(removed[c][tested].sum()),
                     "share_of_removed_about_the_same_section": round(float(same[c][tested].sum() / max(removed[c][tested].sum(), 1)), 4),
                     **{m: {"value": cluster_interval(scores[f"{c}/{m}"][tested], groups), "gain": cluster_interval((scores[f"{c}/{m}"] - scores[f"frozen/{m}"])[tested], groups)} for m in METRICS}}
    rows = {"id": [d["ids"][i] for i in tested], "closest_overlap": np.round(closest[tested], 4).tolist(), **{f"removed/{c}": removed[c][tested].tolist() for c in names[1:]},
            **{key: np.round(v[tested], 4).tolist() for key, v in scores.items()}}
    return report, rows


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--settings-from", default="answered_before_v1", help="run ID of scripts/103")
    args = parser.parse_args()
    out_path = Path("results/runs") / f"{args.run_id}.json"
    if out_path.exists():
        raise FileExistsError(f"Frozen output exists: {out_path}. Choose a new --run-id.")
    shared = import_script("answered_before", "103_answered_before.py")
    source = json.loads((Path("results/runs") / f"{args.settings_from}.json").read_text(encoding="utf-8"))
    vectors_in = str(shared.vector_dir(source["encoders"]["bsard"]))
    started, results, per_query = time.time(), {}, {}
    with ProcessPoolExecutor(3) as pool:  # the largest benchmark first
        jobs = {b: pool.submit(run_one, b, source["results"][b]["settings_per_split"], vectors_in) for b in ("ilsic", "stard", "dhara", "bsard")}
    for b in BENCHMARKS:
        results[b], per_query[b] = jobs[b].result()
        r = results[b]
        print(f"{b}: {r['test_questions']} test questions, median overlap with the closest training question {r['median_overlap_with_the_closest_training_question']}, frozen Hit@10 {r['frozen']['hit10']['mean']:.3f}")
        for c in to_remove(np.zeros((1, 9)), np.zeros((1, 9))):
            x = r[c]
            print(f"   {c:12s} affects {x['share_of_test_questions_affected']:.3f}, same section {x['share_of_removed_about_the_same_section']:.2f}  Hit@10 {x['hit10']['value']['mean']:.3f}  gain {x['hit10']['gain']['mean']:+.3f} {x['hit10']['gain']['ci95']}")
    out_path.write_text(json.dumps({
        "run_id": args.run_id, "script": "scripts/109_close_questions_removed.py", "status": "exploratory", "settings_from": args.settings_from, "encoders": source["encoders"],
        "overlap": "Jaccard index of character 5-grams", "interval": "95% percentile bootstrap, 10,000 samples, over source cases (Dhara) or questions",
        "results": results, "per_query": per_query, "seconds": round(time.time() - started),
    }, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    print(f"wrote {out_path} after {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
