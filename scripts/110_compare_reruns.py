"""Does a second person get the same numbers? Compare the frozen demand-study runs with their reruns.

    python scripts/110_compare_reruns.py --suffix sifat_v1 --run-id rerun_comparison_sifat_v1

Three comparisons, each with a tolerance of 0.001:

    results      every number under `results` of a frozen run and of its rerun, and the chosen settings
    per_query    every per-question number. A mean can agree while the questions behind it do not
    plan         every number we measured that section 2 of the plan prints, read again from the reruns.
                 The printed text has to occur in the plan, so an edited plan makes this fail loudly

Numbers that the plan copies from other papers are not measurements of ours and are not
checked here. Nothing is refitted: the reruns are made with the scripts themselves.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

RUNS = Path("results/runs")
PLAN = Path("docs/research/BLP_2027_TEAM_PLAN.md")
FROZEN = {
    "question_blind_control": "question_blind_control_v1", "answered_question_adapter": "answered_question_adapter_v2",
    "wording_or_demand": "wording_or_demand_v3", "answered_before": "answered_before_v1", "published_benchmarks": "published_benchmarks_v1",
    "same_section_removed": "same_section_removed_v1", "close_questions_removed": "close_questions_removed_v1", "demand_rehearsal": "demand_rehearsal_v2",
}
MEASURED = ("results", "power", "chosen_per_fold", "per_query", "per_query_all_training_questions", "per_article_development", "citation_review")

ADAPTER, WORDING, SEEN, REMOVAL, CLOSE, PUBLISHED, REHEARSAL = (
    "answered_question_adapter", "wording_or_demand", "answered_before", "same_section_removed", "close_questions_removed", "published_benchmarks", "demand_rehearsal")


def section_two() -> list[tuple[str, str, str, list[float]]]:
    """(run, path, how the plan prints it, printed mean and interval)."""
    rows = []

    def add(run: str, path: str, *printed: float, style: str = "plain") -> None:
        rows.append((run, path, style, list(printed)))

    for b, seen, frozen, vote, adapter, others, same in (
            ("dhara", 88, 0.354, 0.725, 0.790, 0.533, (-0.060, -0.096, -0.024)), ("ilsic", 99, 0.353, 0.761, 0.793, 0.518, (-0.280, -0.311, -0.249)),
            ("stard", 72, 0.625, 0.740, 0.807, 0.260, (0.020, 0.001, 0.039)), ("bsard", 92, 0.356, 0.748, 0.811, 0.554, (-0.029, -0.108, 0.049))):
        everything = f"{b} > by_training_size > all"
        add(SEEN, f"{everything} > answered_before", seen, style="percent")
        add(SEEN, f"{b} > zero_shot > hit10", frozen)
        add(SEEN, f"{everything} > nearest_questions/hit10 > value", vote)
        add(SEEN, f"{everything} > adapter/hit10 > value", adapter)
        add(REMOVAL, f"{b} > adapter > hit10 > nearest_others > gain", others, style="signed")
        add(REMOVAL, f"{b} > adapter > hit10 > same_section > gain", *same, style="signed")
    for b, x in (("dhara", 0.024), ("ilsic", -0.223), ("stard", -0.192), ("bsard", -0.118)):
        add(REMOVAL, f"{b} > default_settings > adapter > hit10 > same_section > gain", x, style="signed")
    for b, kept, of in (("dhara", 0.057, 0.386), ("stard", 0.061, 0.178), ("bsard", 0.162, 0.480)):
        add(REMOVAL, f"{b} > move_only > hit10 > same_section > gain", kept, style="signed")
        add(REMOVAL, f"{b} > move_only > hit10 > all > gain", of, style="signed")
    add(REMOVAL, "ilsic > move_only > hit10 > same_section > gain", -0.121, style="loss")
    for b, share, left, of in (("dhara", 2.5, 0.421, 0.435), ("ilsic", 1.6, 0.426, 0.440), ("stard", 9.5, 0.122, 0.182), ("bsard", 86, 0.333, 0.455)):
        add(CLOSE, f"{b} > overlap_0.2 > share_of_test_questions_affected", share, style="percent")
        add(CLOSE, f"{b} > closest_5 > hit10 > gain", left, style="signed")
        add(CLOSE, f"{b} > all > hit10 > gain", of, style="signed")
    add(CLOSE, "bsard > overlap_0.2 > hit10 > gain", 0.293, style="signed")

    vote, ours, strict = "vote of the nearest training questions", "adapter", "adapter, training questions with cosine >= 0.95 removed"
    for path, *printed in ((f"bsard > ours > {vote} > MAP", 0.571), (f"bsard > ours > {ours} > MAP", 0.638, 0.583, 0.692), (f"bsard > ours > {vote} > R@100", 0.777),
                           (f"bsard > ours > {ours} > R@100", 0.883, 0.845, 0.919), (f"stard > ours > {vote} > R@10", 0.628), (f"stard > ours > {ours} > R@10", 0.699, 0.679, 0.719),
                           (f"stard > ours > {vote} > R@100", 0.821), (f"stard > ours > {ours} > R@100", 0.876, 0.862, 0.890),
                           (f"bsard > ours > {strict} > MAP", 0.517, 0.462, 0.572), (f"bsard > ours > {strict} > R@100", 0.828, 0.784, 0.870)):
        add(PUBLISHED, path, *printed)

    for contrast, *three in (("dhara > effects > natural, same size vs each asked section once", (0.060, 0.034, 0.086), (0.009, -0.009, 0.026), (0.051, 0.021, 0.082)),
                             ("ilsic > effects > natural, 400 vs court cases, 400", (0.191, 0.164, 0.217), (0.043, 0.026, 0.060), (0.148, 0.114, 0.180)),
                             ("ilsic > effects > natural, 2000 vs court cases, 2000", (0.137, 0.116, 0.158), (0.104, 0.082, 0.126), (0.033, 0.005, 0.062))):
        for effect, printed in zip(("demand", "wording", "demand_minus_wording"), three):
            add(WORDING, f"{contrast}/tuned > hit10 > {effect}", *printed, style="signed")

    add(ADAPTER, "systems > adapter > hit10 > value", 0.792)
    add(ADAPTER, "systems > zero_shot > hit10 > value", 0.354)
    add(ADAPTER, "systems > adapter > ndcg10 > value", 0.547)
    add(ADAPTER, "systems > zero_shot > ndcg10 > value", 0.180)
    for path, *printed in (("systems > adapter > hit10 > minus_baseline", 0.438, 0.385, 0.488), ("adapter_minus > question_blind > hit10 > minus_baseline", 0.269, 0.223, 0.316),
                           ("adapter_minus > popularity_only > hit10 > minus_baseline", 0.094, 0.063, 0.125), ("adapter_minus > nearest_questions > hit10 > minus_baseline", 0.065, 0.035, 0.096),
                           ("controls > shuffled_answers > hit10 > minus_baseline", 0.183, 0.130, 0.236), ("transfer > prot_to_ajke > hit10 > minus_baseline", 0.457, 0.304, 0.600),
                           ("transfer > ajke_to_prot > hit10 > minus_baseline", 0.280, 0.226, 0.336), ("wording > trained_on_paraphrase_tested_on_original > hit10 > minus_baseline", 0.396, 0.344, 0.446),
                           ("min: other_encoders > * > hit10 > minus_baseline", 0.369), ("max: other_encoders > * > hit10 > minus_baseline", 0.431),
                           ("synthetic > adapter > hit10 > minus_baseline", 0.013, -0.017, 0.044), ("labels_printed_by_advocates > all > adapter > hit10 > minus_baseline", 0.291, 0.164, 0.418),
                           ("limits > no_shared_act > adapter > hit10 > minus_baseline", -0.073, -0.107, -0.039),
                           ("labels_printed_by_advocates > all > question_blind > hit10 > minus_baseline", -0.164, -0.327, 0.018)):
        add(ADAPTER, path, *printed, style="signed")
    for path, x in (("macro_hit10_over_sections > adapter", 0.606), ("macro_hit10_over_sections > zero_shot", 0.361),
                    ("rare_sections_at_most_5_questions > adapter > hit10 > value", 0.507), ("rare_sections_at_most_5_questions > zero_shot > hit10 > value", 0.359)):
        add(ADAPTER, path, x)
    add(WORDING, "dhara > all_synthetic_questions > adapter > hit10 > minus_baseline", 0.181, 0.134, 0.230, style="signed")
    add(REHEARSAL, "mean_of_views > contrasts > adapter - zero_shot > hit10", 0.142, 0.068, 0.216, style="signed")
    by_section = "mean_of_views > adapter_gain_by_section"
    add(REHEARSAL, f"{by_section} > share_answered_before", 74, style="percent")
    add(REHEARSAL, f"{by_section} > gain_if_answered_before", 0.200, 0.110, 0.294, style="signed")
    add(REHEARSAL, f"{by_section} > gain_if_never_answered", -0.020, -0.093, 0.048, style="signed")
    return rows


def printed_text(style: str, values: list[float]) -> str:
    """The characters the plan uses for these numbers, with its typographic minus sign."""
    mean, interval = values[0], values[1:]
    head = {"plain": f"{mean:.3f}", "signed": f"{mean:+.3f}", "loss": f"loses {-mean:.3f}", "percent": f"{mean:g}%"}[style]
    if interval:
        head += f" [{interval[0]:.3f}, {interval[1]:.3f}]"
    return head.replace("-", "\u2212")


def pick(results: dict, path: str) -> list[float]:
    """Mean and interval at a path. "min: a > * > b" is the smallest mean among all matches."""
    choose, _, path = path.rpartition(": ")
    nodes = [results]
    for key in path.split(" > "):
        nodes = [child for node in nodes for child in (node.values() if key == "*" else [node[key]])]
    entries = [[n["mean"], *n.get("ci95", [])] if isinstance(n, dict) else [n] for n in nodes]
    return [{"min": min, "max": max}[choose](e[0] for e in entries)] if choose else entries[0]


def differences(a, b, path: str = "") -> tuple[int, list[dict]]:
    """How many numbers two JSON trees share, and every place where they differ."""
    if isinstance(a, dict) and isinstance(b, dict):
        count, out = 0, [{"path": f"{path} > {k}", "problem": "only in one run"} for k in a.keys() ^ b.keys()]
        for k in a.keys() & b.keys():
            n, found = differences(a[k], b[k], f"{path} > {k}" if path else str(k))
            count, out = count + n, out + found
        return count, out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return 0, [{"path": path, "problem": f"{len(a)} and {len(b)} entries"}]
        count, out = 0, []
        for i, (x, y) in enumerate(zip(a, b)):
            n, found = differences(x, y, f"{path}[{i}]")
            count, out = count + n, out + found
        return count, out
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return 1, [] if math.isclose(a, b, abs_tol=1e-9) else [{"path": path, "frozen": a, "rerun": b, "difference": round(abs(a - b), 6)}]
    return 0, [] if a == b else [{"path": path, "frozen": a, "rerun": b, "problem": "not equal"}]


def crosses_a_cutoff(f: dict) -> bool:
    """A rank that moved past place 1, 10 or 100 changes a metric; 3098 instead of 3099 does not."""
    return any((f["frozen"] <= c) != (f["rerun"] <= c) for c in (1, 10, 100))


def summarize(count: int, found: list[dict], tolerance: float) -> dict:
    numeric = [f for f in found if "difference" in f]
    ranks = [f for f in numeric if f["path"].endswith("rank")]
    scores = [f for f in numeric if not f["path"].endswith("rank")]
    return {"numbers": count, "different_at_all": len(scores), "largest_difference": max((f["difference"] for f in scores), default=0.0),
            "above_tolerance": sum(f["difference"] > tolerance + 1e-9 for f in scores), "not_comparable": len(found) - len(numeric),
            "ranks_that_moved": len(ranks), "ranks_that_crossed_a_cutoff": sum(map(crosses_a_cutoff, ranks)),
            "largest": sorted(scores, key=lambda f: -f["difference"])[:20], "moved_ranks": ranks[:20], "other": [f for f in found if "problem" in f][:20]}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--suffix", default="sifat_v1", help="a rerun is named <study>_<suffix>")
    parser.add_argument("--tolerance", type=float, default=0.001)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    out_path = RUNS / f"{args.run_id}.json"
    if out_path.exists():
        raise FileExistsError(f"Frozen output exists: {out_path}. Choose a new --run-id.")
    read = lambda name: json.loads((RUNS / f"{name}.json").read_text(encoding="utf-8"))  # noqa: E731
    reruns = {study: read(f"{study}_{args.suffix}") for study in FROZEN}

    by_run = {}
    for study, frozen_name in FROZEN.items():
        frozen, parts = read(frozen_name), {}
        for block in (k for k in MEASURED if k in frozen or k in reruns[study]):
            parts["per_query" if block.startswith("per_") else block] = summarize(*differences(frozen.get(block), reruns[study].get(block)), args.tolerance)
        by_run[study] = {"frozen": frozen_name, "rerun": f"{study}_{args.suffix}", **parts}
        print(f"{study}: " + "; ".join(f"{k}: {v['numbers']} numbers, {v['different_at_all']} differ, largest {v['largest_difference']:.4f}, above tolerance {v['above_tolerance']}, not comparable {v['not_comparable']}, ranks moved {v['ranks_that_moved']} (over a cutoff {v['ranks_that_crossed_a_cutoff']})"
                                       for k, v in parts.items()))

    text = PLAN.read_text(encoding="utf-8")
    text = text[text.index("## 2. Evidence so far"): text.index("## 3. What is new")].replace("**", "")
    plan = []
    for study, path, style, printed in section_two():
        quote = printed_text(style, printed)
        got = pick(reruns[study]["results"], path)[: len(printed)]
        scale, step = (100, 1 if float(printed[0]).is_integer() else 0.1) if style == "percent" else (1, 0.001)
        gap = [abs(scale * g - p) for g, p in zip(got, printed)]
        # a printed number is rounded, so it may lie half a step from the run it was copied from
        plan.append({"printed": quote, "in_plan": quote in text, "run": f"{study}_{args.suffix}", "path": path, "rerun": got,
                     "matches": all(d <= step / 2 + args.tolerance * scale * (style != "percent") + 1e-9 for d in gap)})
    bad = [row for row in plan if not (row["in_plan"] and row["matches"])]
    print(f"plan, section 2: {len(plan)} entries with {sum(len(r['rerun']) for r in plan)} numbers, {len(bad)} do not match")
    for row in bad:
        print("   ", row)
    out_path.write_text(json.dumps({
        "run_id": args.run_id, "script": "scripts/110_compare_reruns.py", "tolerance": args.tolerance,
        "what": "Frozen runs against reruns by a second person on another machine. `different_at_all` counts any difference in the saved digits.",
        "runs": by_run, "plan_section_2": {"entries": len(plan), "not_matching": len(bad), "rows": plan},
    }, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
