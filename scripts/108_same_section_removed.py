"""Is it the section? Take away the answered questions that share one with the test question.

    python scripts/108_same_section_removed.py --run-id <new_id>      # after scripts/103; ~2 min on a CPU

scripts/103 compares test questions whose section was answered before with test questions
whose section was not. Those are different questions, and on two benchmarks the second group
has fewer than twenty. Here the test question stays the same and its training set changes:

    all              every training question
    same_section     without the training questions that share a section with it
    random_others    without equally many training questions about other sections
    nearest_others   without equally many, the most similar in text, about other sections

If answered questions help because the section comes up again, only the second set loses
the gain. If they help because similar texts are around, the last one loses it as well.

Only test questions with at least one such training question are used; for the rest the sets
are equal. When more than half of the training questions share a section, all others go.
Settings are the ones chosen in scripts/103 (--settings-from). They suit ordinary test
questions, where strong votes pay off, so they also do more harm when the section is new.
`default_settings` repeats everything with the defaults of the adapter. The width of the
similarity stays that of the full training set. Leaving out questions does not need a new
fit: with A = (K + rI)^-1, removed rows S and kept rows R, the weights of the kept questions
are k_R (A_RR - A_RS A_SS^-1 A_SR). tests/test_demand_study.py compares this with a refit.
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
from dhara.provision_eval import cluster_interval  # noqa: E402

BENCHMARKS = ("dhara", "ilsic", "stard", "bsard")
REMOVED = ("same_section", "random_others", "nearest_others")
METRICS = ("hit10", "ndcg10")
DEFAULT = (0.1, 0.3, 0.4)  # ridge, width and vote of AnsweredQuestionAdapter.fit


def import_script(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def weights_without(inverse: np.ndarray, k: np.ndarray, removed: np.ndarray) -> np.ndarray:
    """Weights of the training questions for one new question, as if the removed ones had never been fitted."""
    k = k.copy()
    k[removed] = 0
    b = k @ inverse
    out = b - np.linalg.solve(inverse[np.ix_(removed, removed)], b[removed]) @ inverse[removed]
    out[removed] = 0
    return out


def one_split(d: dict, target: np.ndarray, train: np.ndarray, test: np.ndarray, settings: list, seed: int) -> tuple[np.ndarray, dict]:
    """Per-question metrics of every training set, for the test questions that share a section with a training question."""
    ridge, width, vote = settings
    q, index, rng = d["q"].astype(np.float64), d["index"], np.random.default_rng(seed)
    answered = np.unique(np.concatenate([d["gold"][i] for i in train]))
    column = np.full(len(index.names), -1)
    column[answered] = np.arange(len(answered))
    answers = np.zeros((len(train), len(answered)))
    for i, t in enumerate(train):
        answers[i, column[d["gold"][t]]] = 1
    shares = np.stack([answers[:, column[g][column[g] >= 0]].any(axis=1) for g in (d["gold"][t] for t in test)])
    test, shares = test[shares.any(axis=1)], shares[shares.any(axis=1)]

    scale = width * median_distance(q[train])
    inverse = np.linalg.inv(similarity(q[train], q[train], scale) + ridge * np.eye(len(train)))
    cosine = q[test] @ q[train].T
    k = np.exp((cosine - 1) / scale)
    weights = {"all": k @ inverse, **{name: np.empty_like(k) for name in REMOVED}}
    for i, same in enumerate(shares):
        others = np.flatnonzero(~same)
        n = min(same.sum(), len(others))
        gone = {"same_section": np.flatnonzero(same), "random_others": rng.choice(others, n, replace=False), "nearest_others": others[np.argsort(-cosine[i, others])[:n]]}
        for name, rows in gone.items():
            weights[name][i] = weights_without(inverse, k[i], rows)

    moves = unit(np.stack([target[d["gold"][t]].astype(np.float64).mean(axis=0) for t in train])) - q[train]
    gold = [d["gold"][t] for t in test]
    out = {"frozen": index.evaluate_many(q[test], gold, {"frozen": 0.0}, with_acts=False)["frozen"]}
    for name, a in weights.items():
        votes = (answered, vote * np.maximum(0, a @ answers).astype(np.float32))
        parts = index.evaluate_many(unit(q[test] + a @ moves), gold, {"adapter": votes, "move_only": 0.0}, with_acts=False)
        out |= {f"{variant}/{name}": part for variant, part in parts.items()}
    return test, {system: {m: v[m] for m in METRICS} for system, v in out.items()} | {"removed": shares.sum(axis=1)}


def run_one(benchmark: str, settings: list, vectors_in: str) -> tuple[dict, dict]:
    shared = import_script("answered_before", "103_answered_before.py")
    d = shared.load(benchmark, import_script("question_blind", "98_question_blind_control.py").load(), Path(vectors_in))
    target = d["index"].centroids()
    parts = [one_split(d, target, train, test, chosen, seed) for seed, ((train, test), chosen) in enumerate(zip(d["splits"], settings))]
    rows = np.concatenate([t for t, _ in parts])
    removed = np.concatenate([p["removed"] for _, p in parts])
    x = {f"{system}/{m}": np.concatenate([p[system][m] for _, p in parts]) for system in parts[0][1] if system != "removed" for m in METRICS}
    groups = [d["groups"][i] for i in rows]
    report = {"test_questions": sum(len(test) for _, test in d["splits"]), "with_a_shared_section": len(rows),
              "training_questions": round(float(np.mean([len(train) for train, _ in d["splits"]]))),
              "removed_median": float(np.median(removed)), "removed_90th_percentile": float(np.quantile(removed, 0.9)),
              "frozen": {m: cluster_interval(x[f"frozen/{m}"], groups) for m in METRICS}}
    for variant in ("adapter", "move_only"):
        report[variant] = {}
        for m in METRICS:
            entry = {name: {"value": cluster_interval(x[f"{variant}/{name}/{m}"], groups),
                            "gain": cluster_interval(x[f"{variant}/{name}/{m}"] - x[f"frozen/{m}"], groups)} for name in ("all", *REMOVED)}
            for name in ("random_others", "nearest_others"):
                entry[f"{name}_minus_same_section"] = cluster_interval(x[f"{variant}/{name}/{m}"] - x[f"{variant}/same_section/{m}"], groups)
            report[variant][m] = entry
    return report, {"id": [d["ids"][i] for i in rows], "removed": removed.tolist(), **{key: np.round(v, 4).tolist() for key, v in x.items()}}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--settings-from", default="answered_before_v1", help="run ID of scripts/103")
    parser.add_argument("--only", nargs="+", choices=BENCHMARKS, default=BENCHMARKS)
    args = parser.parse_args()
    out_path = Path("results/runs") / f"{args.run_id}.json"
    if out_path.exists():
        raise FileExistsError(f"Frozen output exists: {out_path}. Choose a new --run-id.")
    shared = import_script("answered_before", "103_answered_before.py")
    source = json.loads((Path("results/runs") / f"{args.settings_from}.json").read_text(encoding="utf-8"))
    vectors_in = str(shared.vector_dir(source["encoders"]["bsard"]))
    started = time.time()
    chosen = {b: source["results"][b]["settings_per_split"] for b in args.only}
    with ProcessPoolExecutor(3) as pool:  # the largest benchmark first, so that its two jobs overlap
        order = sorted(args.only, key=lambda b: b != "ilsic")
        jobs = {(b, name): pool.submit(run_one, b, settings, vectors_in) for b in order for name, settings in (("chosen", chosen[b]), ("default", [DEFAULT] * len(chosen[b])))}
    results, per_query = {}, {}
    for b in args.only:
        results[b], per_query[b] = jobs[b, "chosen"].result()
        report, per_query[f"{b}, default settings"] = jobs[b, "default"].result()
        r = results[b]
        r["default_settings"] = {variant: report[variant] for variant in ("adapter", "move_only")}
        print(f"{b}: {r['with_a_shared_section']} of {r['test_questions']} test questions, {r['training_questions']} training questions, median removed {r['removed_median']:.0f}, frozen Hit@10 {r['frozen']['hit10']['mean']:.3f}")
        for variant in ("adapter", "move_only"):
            e = r[variant]["hit10"]
            print(f"   {variant:9s} gain  " + "  ".join(f"{name} {e[name]['gain']['mean']:+.3f} {e[name]['gain']['ci95']}" for name in ("all", *REMOVED)))
            print(f"   {'':9s} minus same_section: random {e['random_others_minus_same_section']}, nearest {e['nearest_others_minus_same_section']}", flush=True)
        e = r["default_settings"]["adapter"]["hit10"]
        print("   default settings, adapter gain  " + "  ".join(f"{name} {e[name]['gain']['mean']:+.3f} {e[name]['gain']['ci95']}" for name in ("all", *REMOVED)))
    out_path.write_text(json.dumps({
        "run_id": args.run_id, "script": "scripts/108_same_section_removed.py", "status": "exploratory", "settings_from": args.settings_from, "encoders": source["encoders"],
        "interval": "95% percentile bootstrap, 10,000 samples, over source cases (Dhara) or questions", "results": results, "per_query": per_query, "seconds": round(time.time() - started),
    }, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    print(f"wrote {out_path} after {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
