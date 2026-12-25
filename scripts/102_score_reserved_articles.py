"""The one confirmatory test: advocate articles nobody has scored, with settings fixed in advance.

    python scripts/102_score_reserved_articles.py --part development --run-id <new_id>
    python scripts/102_score_reserved_articles.py --part reserved --run-id demand_confirmatory_v1

The reserved part is refused until (1) configs/blp_demand_study_v1.json has
"method_locked": true and (2) a person has answered y or n for every printed citation of
the reserved articles in data/interim/advocate_citation_review_v1.csv. Citations marked
n are dropped, and an article with none left is excluded and counted.

The development part runs without either condition, as a rehearsal. Its numbers are
exploratory. It also estimates how often the test would succeed with as many articles as
the reserved part has.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dhara.adapter import question_blind_scores  # noqa: E402
from dhara.provision_eval import cluster_interval  # noqa: E402

CONFIG = Path("configs/blp_demand_study_v1.json")
REVIEW = Path("data/interim/advocate_citation_review_v1.csv")
ANSWERS = {"y": True, "yes": True, "n": False, "no": False}


def import_script(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def reviewed_items(items: list[dict], review: list[dict], require_review: bool) -> tuple[list[dict], dict]:
    """Keep the citations a person confirmed. Raises if a required answer is missing."""
    answer = {(r["item_id"], r["provision_id"]): r["same_citation_y_n"].strip().lower() for r in review}
    kept, tally, missing = [], Counter(), []
    for item in items:
        confirmed = []
        for p in item["cited_provision_ids"]:
            given = answer.get((item["item_id"], p), "")
            if given in ANSWERS:
                tally["confirmed" if ANSWERS[given] else "rejected"] += 1
                if ANSWERS[given]:
                    confirmed.append(p)
            else:
                missing.append((item["item_id"], p))
                if not require_review:
                    confirmed.append(p)
        if confirmed:
            kept.append({**item, "cited_provision_ids": confirmed})
        else:
            tally["articles_without_a_confirmed_citation"] += 1
    if require_review and missing:
        raise SystemExit(f"{len(missing)} citations have no y/n answer in {REVIEW}, for example {missing[0]}")
    tally["unreviewed"] = len(missing)
    return kept, dict(tally)


def power(differences: np.ndarray, articles: int, gain: float | None = None, studies: int = 2000, flips: int = 1000) -> float:
    """Share of simulated studies in which the two-sided sign-flip test gives p < 0.05.

    A study draws its articles from `differences` with replacement. `gain` shifts them to that mean."""
    x, rng, found = np.asarray(differences, dtype=float), np.random.default_rng(0), 0
    if gain is not None:
        x = x - x.mean() + gain
    for _ in range(studies):
        study = rng.choice(x, articles)
        null = np.abs((rng.integers(0, 2, (flips, articles)) * 2 - 1) @ study)
        found += (null >= abs(study.sum()) - 1e-9).mean() < 0.05
    return round(float(found / studies), 3)


def check_lock(config: dict, part: str) -> None:
    if part == "reserved" and not config["method_locked"]:
        raise SystemExit("The reserved articles stay unscored until method_locked is true (team decision, see the config).")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--part", choices=("development", "reserved"), required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    out_path = Path("results/runs") / f"{args.run_id}.json"
    if out_path.exists():
        raise FileExistsError(f"Frozen output exists: {out_path}. Choose a new --run-id.")
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    check_lock(config, args.part)

    main_script = import_script("adapter_study", "100_answered_question_adapter.py")
    cue_study = import_script("cue_study", "97_run_cue_study.py")
    if hashlib.sha256(main_script.CORPUS.read_bytes()).hexdigest() != config["corpus_sha256"]:
        raise ValueError("corpus does not match the protocol")
    items = [r for r in main_script.read_jsonl(Path(config["confirmatory_set"]["items"])) if r["kind"] == "article" and r["part"] == args.part]
    with REVIEW.open(encoding="utf-8-sig", newline="") as fh:
        items, tally = reviewed_items(items, list(csv.DictReader(fh)), require_review=args.part == "reserved")

    s = main_script.Study()
    settings, linear = config["settings"]["adapter"], config["settings"]["linear_popularity"]
    everything = np.arange(s.n)
    # 40 of the 480 questions come from other articles of the same website, so repeat without them.
    newspapers = np.flatnonzero(s.source != "lawy")
    blind = question_blind_scores(s.gold, s.n_provisions)
    by_id = {item["item_id"]: item for item in items}
    endpoints = [config["primary_endpoint"], *config["secondary_endpoints"]]
    views, names = {}, sorted(by_id)
    for view in config["confirmatory_set"]["query_views"]:
        ids = json.loads((s.index_dir / f"{view}_query.json").read_text(encoding="utf-8"))
        at = {name: i for i, name in enumerate(ids)}
        if missing := [n for n in names if n not in at]:
            raise ValueError(f"{len(missing)} articles have no query vector; rerun scripts/99 with --encode")
        vectors = np.load(s.index_dir / f"{view}_query.npy")[[at[n] for n in names]]
        gold = [s.index.rows(by_id[n]["cited_provision_ids"]) for n in names]
        moved, common = s.adapt_linear(everything, vectors, **linear)
        systems = {
            "zero_shot": s.index.evaluate(vectors, gold),
            "question_blind": s.index.evaluate(np.zeros_like(vectors), gold, blind),
            "popularity_only": s.index.evaluate(vectors, gold, common),
            "linear_popularity": s.index.evaluate(moved, gold, common),
            "adapter": s.evaluate(s.adapt(everything, vectors, **settings), gold),
            "adapter_newspapers": s.evaluate(s.adapt(newspapers, vectors, **settings), gold),
        }
        views[view] = {name: {m: np.asarray(v[m], dtype=float) for m in endpoints} for name, v in systems.items()}
    seen = np.array([np.isin(g, np.concatenate(s.gold)).any() for g in gold])  # one of its sections answered one of the 480 questions
    average = {name: {m: np.mean([v[name][m] for v in views.values()], axis=0) for m in endpoints} for name in systems}

    results = {}
    for view, scores in {"mean_of_views": average, **views}.items():
        contrasts = {}
        for kind in ("primary_contrasts", "secondary_contrasts"):
            p_values = {}
            for a, b in config[kind]:
                key = f"{a} - {b}"
                contrasts[key] = {"kind": kind.split("_")[0], **{m: cluster_interval(scores[a][m] - scores[b][m], names) for m in endpoints}}
                table = {n: {x: {m: scores[x][m][i] for m in endpoints} for x in (a, b)} for i, n in enumerate(names)}
                p_values[key] = cue_study.sign_flip_p(table, {n: n for n in names}, a, b, config["primary_endpoint"])
            if view == "mean_of_views" and kind == "primary_contrasts":
                for key, p in cue_study.holm(p_values).items():
                    contrasts[key]["holm_p"] = round(p, 5)
        gain = scores["adapter"]["hit10"] - scores["zero_shot"]["hit10"]
        by_section = {"share_answered_before": cluster_interval(seen.astype(float), names), "gain_if_answered_before": cluster_interval(gain, names, weights=seen),
                      "gain_if_never_answered": cluster_interval(gain, names, weights=~seen)}
        results[view] = {"adapter_gain_by_section": by_section, "n": len(names), "systems": {name: {m: cluster_interval(v[m], names) for m in endpoints} for name, v in scores.items()}, "contrasts": contrasts}
        print(f"{view}: n={len(names)}  " + "  ".join(f"{name} {v['hit10'].mean():.3f}" for name, v in scores.items()))
        for key, c in contrasts.items():
            print(f"   {c['kind']:9s} {key:40s} Hit@10 {c['hit10']['mean']:+.3f} {c['hit10']['ci95']}" + (f"  Holm p={c['holm_p']}" if "holm_p" in c else ""))
        print("   " + "  ".join(f"{k} {v['mean']:+.3f} {v['ci95']}" for k, v in by_section.items()))
    simulated = {}
    if args.part == "development":
        a, b = config["primary_contrasts"][0]
        d, reserved = average[a]["hit10"] - average[b]["hit10"], config["confirmatory_set"]["articles"]
        gains = {"as_on_the_development_articles": None, "true_gain_0.10": 0.10, "true_gain_0.08": 0.08, "true_gain_0.05": 0.05}
        simulated = {"power": {"articles": reserved, **{name: power(d, reserved, g) for name, g in gains.items()}}}
        print("power of the primary test:", simulated["power"])
    per_query = [{"item_id": n, **{view: {name: {m: round(float(v[m][i]), 4) for m in endpoints} for name, v in scores.items()} for view, scores in views.items()}} for i, n in enumerate(names)]
    out_path.write_text(json.dumps({
        "run_id": args.run_id, "script": "scripts/102_score_reserved_articles.py", "part": args.part,
        "status": "confirmatory" if args.part == "reserved" else "exploratory rehearsal", "config": config, "citation_review": tally,
        "results": results, **simulated, "per_query": per_query,
    }, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
