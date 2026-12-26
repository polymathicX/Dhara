"""Two questions left open by the method audit (scripts/112).

    python scripts/114_audit_followup.py --run-id <new_id>      # after scripts/101 and 112; ~4 min on a CPU

    ties          Sections with equal scores share a rank in our metrics. Does that touch the comparison
                  that will be confirmed? Every rank of the 95 development articles, counted both ways.
    interaction   Is citizen wording worth the same whatever the questions are about? Scripts 101 and 112
                  report the effect of the wording twice, with the sections citizens ask about and with
                  other sections. Here is the difference between the two, with its own interval.

`interaction` trains on the same draws as scripts/101 and, without repeated questions, as scripts/112.
The run stops if the wording effects of the frozen runs do not come out again. The reserved articles
are not scored.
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
from dhara.provision_eval import cluster_interval  # noqa: E402

RUNS = Path("results/runs")
FLAT, SAME = "each asked section once", "natural, same size"
WORDINGS = ("citizen", "synthetic")


def import_script(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_ties() -> dict:
    study, audit = import_script("adapter_study", "100_answered_question_adapter.py"), import_script("audit", "112_audit_demand_method.py")
    s, config = study.Study(), json.loads(Path("configs/blp_demand_study_v1.json").read_text(encoding="utf-8"))
    items = sorted((r for r in study.read_jsonl(study.ADVOCATE) if r["kind"] == "article" and r["part"] == "development"), key=lambda r: r["item_id"])
    gold, everything = [s.index.rows(r["cited_provision_ids"]) for r in items], np.arange(s.n)
    ranks = {"zero_shot": [], "linear_popularity": [], "adapter": []}
    for view in config["confirmatory_set"]["query_views"]:
        at = {name: i for i, name in enumerate(json.loads((s.index_dir / f"{view}_query.json").read_text(encoding="utf-8")))}
        q = np.load(s.index_dir / f"{view}_query.npy", mmap_mode="r")[[at[r["item_id"]] for r in items]]
        for name, (vectors, bonus) in {"zero_shot": (q, 0.0), "linear_popularity": s.adapt_linear(everything, q, **config["settings"]["linear_popularity"]),
                                       "adapter": s.adapt(everything, q, **config["settings"]["adapter"])}.items():
            ranks[name] += [audit.ranks_both_ways(row, np.unique(g)) for row, g in zip(s.index.scores(vectors, bonus), gold)]
    return {"articles": len(items), "order": "[as the project counts, each place given out once and ties against us]",
            "systems": {name: {"rankings": len(pairs), "rankings_with_ties": sum(not np.array_equal(a, b) for a, b in pairs),
                               "hit10": [round(float(np.mean([r[v][0] <= 10 for r in pairs])), 4) for v in (0, 1)],
                               "ndcg10": [round(float(np.mean([audit.ndcg10(r[v]) for r in pairs])), 4) for v in (0, 1)]} for name, pairs in ranks.items()}}


def cell(kind: str, demand: str, size: int, draw: int) -> dict:
    name = ("wording_or_demand", "101_wording_or_demand.py") if kind == "frozen design" else ("audit", "112_audit_demand_method.py")
    module = import_script(*name)
    return (module.ilsic_cell if kind == "frozen design" else module.distinct_cell)(demand, size, draw)


def dhara_fold(k: int) -> dict:
    wording = import_script("wording_or_demand", "101_wording_or_demand.py")
    wording.DharaPairs.DEMANDS = (FLAT, SAME)
    return wording.dhara_fold(wording.SYNTHETIC, "cpu", k)


def interaction(natural: dict, other: dict) -> dict[str, np.ndarray]:
    """What citizen wording adds with the asked sections, with other sections, and the difference."""
    right, wrong = (x["citizen"] - x["synthetic"] for x in (natural, other))
    return {"wording_with_the_asked_sections": right, "wording_with_other_sections": wrong, "difference": right - wrong}


def summary(grid: dict, chosen: dict, fixed: dict, groups) -> dict:
    """`grid[demand][wording]` maps a setting to Hit@10, one row per training draw."""
    out = {}
    for name in ("tuned", *fixed):
        cells = {d: {w: chosen[d][w] if name == "tuned" else grid[d][w][fixed[name]] for w in WORDINGS} for d in ("natural", "other")}
        out[name] = {k: cluster_interval(x, groups) for k, x in interaction(cells["natural"], cells["other"]).items()}
    settings = [cluster_interval(interaction(*({w: grid[d][w][s] for w in WORDINGS} for d in ("natural", "other")))["difference"], groups) for s in grid["natural"]["citizen"]]
    out["difference_at_every_setting"] = {"settings": len(settings), "smallest": min(x["mean"] for x in settings), "largest": max(x["mean"] for x in settings),
                                          "interval_above_zero": sum(x["ci95"][0] > 0 for x in settings), "interval_below_zero": sum(x["ci95"][1] < 0 for x in settings)}
    return out


def check_interaction(pool) -> dict:
    wording = import_script("wording_or_demand", "101_wording_or_demand.py")
    draws, first, out = range(wording.DRAWS), wording.DRAWS_FOR_SETTINGS, {}
    jobs = [(kind, demand, size, draw) for kind, sizes in (("frozen design", (2000, 400)), ("no question twice", (900, 400))) for size in sizes for demand in ("court cases", "natural") for draw in draws]
    ilsic, folds = {job: pool.submit(cell, *job) for job in jobs}, [pool.submit(dhara_fold, k) for k in range(5)]

    d = wording.DharaPairs()
    parts = [f.result() for f in folds]

    def gather(demand: str, w: str, pick) -> np.ndarray:
        hits = np.zeros((len(draws), len(d.probes)))
        for k, part in enumerate(parts):
            setting = pick(part[demand]["chosen"][w])
            for draw in draws:
                hits[draw, d.folds == k] = part[demand]["grid"][w][draw][setting]["hit10"]
        return hits

    names = {"natural": SAME, "other": FLAT}
    grid = {key: {w: {s: gather(demand, w, lambda _: s) for s in parts[0][demand]["grid"][w][0]} for w in WORDINGS} for key, demand in names.items()}
    out["dhara, 62 pairs"] = summary(grid, {key: {w: gather(demand, w, lambda c: c) for w in WORDINGS} for key, demand in names.items()}, wording.FIXED, d.case)

    groups = list(range(len(wording.ilsic_data()["gold"])))
    for kind, size in dict.fromkeys((job[0], job[2]) for job in jobs):
        grid, chosen = {}, {}
        for key, demand in (("natural", "natural"), ("other", "court cases")):
            runs = [ilsic[kind, demand, size, draw].result() for draw in draws]
            grid[key] = {w: {s: np.stack([r[w]["test"][s]["hit10"] for r in runs]) for s in runs[0][w]["test"]} for w in WORDINGS}
            chosen[key] = {w: grid[key][w][wording.best([r[w]["validation"] for r in runs[:first]])] for w in WORDINGS}
        out[f"ilsic, {size} pairs, {kind}"] = summary(grid, chosen, wording.FIXED, groups)
    return out


def check_against_frozen(results: dict, tolerance: float = 0.0011) -> int:
    """The wording effects must be those of the frozen runs. Returns how many numbers were compared."""
    frozen = json.loads((RUNS / "wording_or_demand_v3.json").read_text(encoding="utf-8"))["results"]
    audit = json.loads((RUNS / "method_audit_sifat_v1.json").read_text(encoding="utf-8"))["results"]["distinct"]["effects_hit10"]
    ilsic = lambda n: f"natural, {n} vs court cases, {n}"
    sources = {"dhara, 62 pairs": {v: e["hit10"] for v, e in ((v, frozen["dhara"]["effects"][f"{SAME} vs {FLAT}/{v}"]) for v in ("tuned", "adapter", "move_only", "linear"))}}
    for n in (400, 2000):
        sources[f"ilsic, {n} pairs, frozen design"] = {v: frozen["ilsic"]["effects"][f"{ilsic(n)}/{v}"]["hit10"] for v in ("tuned", "adapter", "move_only", "linear")}
    for n in (400, 900):
        sources[f"ilsic, {n} pairs, no question twice"] = {v: audit[f"{ilsic(n)}/{v}"] for v in ("tuned", "adapter", "move_only", "linear")}
    count = 0
    for design, variants in sources.items():
        for variant, effects in variants.items():
            for ours, theirs in (("wording_with_the_asked_sections", "wording_under_natural_demand"), ("wording_with_other_sections", "wording_under_other_demand")):
                a, b = results[design][variant][ours]["mean"], effects[theirs]["mean"]
                if abs(a - b) > tolerance:
                    raise ValueError(f"{design}, {variant}, {ours}: {a} here and {b} in the frozen run")
                count += 1
    return count


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    out_path = RUNS / f"{args.run_id}.json"
    if out_path.exists():
        raise FileExistsError(f"Frozen output exists: {out_path}. Choose a new --run-id.")
    started = time.time()
    results = {"ties": check_ties()}
    print(json.dumps(results["ties"], indent=1), flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        results["interaction"] = check_interaction(pool)
    matched = check_against_frozen(results["interaction"])
    for design, r in results["interaction"].items():
        print(design, "|", r["difference_at_every_setting"])
        for v in ("tuned", "adapter", "move_only", "linear"):
            print(f"   {v:9s} " + "  ".join(f"{k} {x['mean']:+.3f} {x['ci95']}" for k, x in r[v].items()))
    out_path.write_text(json.dumps({"run_id": args.run_id, "script": "scripts/114_audit_followup.py", "status": "exploratory", "endpoint": "hit10",
                                    "interval": "95% bootstrap over source cases (Dhara) or questions, and over 10 training draws", "wording_effects_equal_to_the_frozen_runs": matched,
                                    "results": results, "seconds": round(time.time() - started)}, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    print(f"wrote {out_path}, {matched} wording effects match the frozen runs, {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
