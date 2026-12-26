"""Headline numbers and figures of the demand study, read from frozen runs.

    python scripts/106_demand_tables.py

Writes results/tables/demand_study_v1.csv (one row per number, with the run and the path
inside it) and two figures under docs/research/figures/. Every number quoted in the plan,
the claim register or the paper should be a row of that table.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

RUNS = Path("results/runs")
TABLE = Path("results/tables/demand_study_v1.csv")
FIGURES = Path("docs/research/figures")
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e3e3e3"

ADAPTER, WORDING, BLIND, SEEN = "answered_question_adapter_v2", "wording_or_demand_v3", "question_blind_control_v1", "answered_before_v1"
REMOVAL, CLOSE, REHEARSAL, PUBLISHED = "same_section_removed_v1", "close_questions_removed_v1", "demand_rehearsal_v2", "published_benchmarks_v1"
AUDIT, FOLLOWUP = "method_audit_sifat_v1", "audit_followup_v1"
SYSTEMS = {"zero_shot": "frozen BGE-M3", "question_blind": "fixed list, question never read", "popularity_only": "frozen BGE-M3 + popularity",
           "nearest_questions": "vote of the nearest answered questions", "linear_popularity": "first version: linear adapter + popularity",
           "votes_only": "adapter, votes only", "move_only": "adapter, move only", "adapter": "adapter"}
BENCHMARKS = ("dhara", "ilsic", "stard", "bsard")
FLAT = "natural, same size vs each asked section once"
CONTRASTS = (("dhara", FLAT), ("ilsic", "natural, 400 vs court cases, 400"), ("ilsic", "natural, 2000 vs court cases, 2000"))


def load(run: str) -> dict | None:
    path = RUNS / f"{run}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def pick(run: dict, path: str) -> dict:
    """The entry at a path. "min: a > * > b" is the smallest mean among all entries that match, "positive: ..." how many means are above zero."""
    choose, _, path = path.rpartition(": ")
    nodes = [run["results"]]
    for key in path.split(" > "):
        nodes = [child for node in nodes for child in (node.values() if key == "*" else [node[key]])]
    entries = [node if isinstance(node, dict) else {"mean": node, "ci95": []} for node in nodes]
    if choose:
        return {"mean": {"min": min, "max": max, "positive": lambda means: sum(x > 0 for x in means)}[choose](e["mean"] for e in entries), "ci95": []}
    return entries[0]


def wanted() -> list[tuple[str, str, str, str]]:
    """(group, label, run, path to a number or to a {mean, ci95} entry)."""
    rows = []

    def add(group: str, label: str, run: str, path: str) -> None:
        rows.append((group, label, run, path))

    main = "Dhara, 480 questions, nested cross-validation"
    for system, label in SYSTEMS.items():
        for m in ("hit10", "ndcg10"):
            add(main, f"{label}, {m}", ADAPTER, f"systems > {system} > {m} > value")
            if system != "zero_shot":
                add(main, f"{label} minus frozen, {m}", ADAPTER, f"systems > {system} > {m} > minus_baseline")
            if system not in ("zero_shot", "adapter"):
                add(main, f"adapter minus {label}, {m}", ADAPTER, f"adapter_minus > {system} > {m} > minus_baseline")
        for part, name in (("without_three_most_common_sections", "without the three most common sections"), ("rare_sections_at_most_5_questions", "sections asked about at most five times")):
            add(name, f"{label}, hit10", ADAPTER, f"{part} > {system} > hit10 > value")
        add("every section counts the same", f"{label}, hit10 averaged over sections", ADAPTER, f"macro_hit10_over_sections > {system}")
    for level in ("section", "act"):
        add(main, f"share of questions whose {level} was asked about in the training folds", ADAPTER, f"asked_in_the_training_folds > {level}")
    add("control", "adapter with fixed settings, hit10", ADAPTER, "fixed_settings > hit10 > value")
    for m in ("value", "minus_baseline"):
        add("control", f"answers shuffled among training questions, hit10 {m}", ADAPTER, f"controls > shuffled_answers > hit10 > {m}")
    for n in (25, 50, 100, 200):
        add("training size", f"{n} answered questions, hit10", ADAPTER, f"curve > {n} > hit10 > value")
        add("training size", f"{n} answered questions minus frozen, hit10", ADAPTER, f"curve > {n} > hit10 > minus_baseline")
    for a, b in (("prot", "ajke"), ("ajke", "prot"), ("prot", "lawy")):
        add("transfer between sources", f"train {a}, test {b}, minus frozen, hit10", ADAPTER, f"transfer > {a}_to_{b} > hit10 > minus_baseline")
    for level, name in (("section", "a section"), ("act", "an Act")):
        for system in ("move_only", "adapter", "linear_popularity"):
            for m in ("hit10", "ndcg10"):
                add("limits", f"no training question shares {name}: {SYSTEMS[system]} minus frozen, {m}", ADAPTER, f"limits > no_shared_{level} > {system} > {m} > minus_baseline")
    for part, n in (("all", 55), ("reply_to_the_question", 22)):
        for system in ("adapter", "question_blind"):
            for m in ("value", "minus_baseline"):
                add(f"sections printed by advocates, {n} questions", f"{SYSTEMS[system]}, hit10 {m}", ADAPTER, f"labels_printed_by_advocates > {part} > {system} > hit10 > {m}")
        add(f"sections printed by advocates, {n} questions", "share where our label names one of the advocate's sections", ADAPTER, f"labels_printed_by_advocates > {part} > our_label_shares_a_section")
    add("original wording", "trained on paraphrases, tested on originals, minus frozen, hit10", ADAPTER, "wording > trained_on_paraphrase_tested_on_original > hit10 > minus_baseline")
    add("original wording", "frozen encoder, original minus paraphrase, hit10", ADAPTER, "wording > zero_shot_original_minus_paraphrase > hit10 > minus_baseline")
    for system in ("move_only", "adapter"):
        add("3,627 synthetic questions on other sections", f"{SYSTEMS[system]} minus frozen, hit10", ADAPTER, f"synthetic > {system} > hit10 > minus_baseline")
    for i in ("index_bge_m3_zeroshot_v1", "index_bge_m3_zeroshot_v6tpl", "index_bge_m3_attempt4_v1", "index_bge_m3_finetuned_v6"):
        add("other frozen indexes", f"{i}, adapter minus its own baseline, hit10", ADAPTER, f"other_encoders > {i} > hit10 > minus_baseline")

    effects = ("demand", "wording", "demand_minus_wording", "wording_under_natural_demand", "wording_under_other_demand")
    for data, contrast in (*CONTRASTS, ("articles", FLAT)):
        for variant in (("tuned",) if data != "articles" else ()) + ("adapter", "move_only", "linear"):
            for m in ("hit10", "ndcg10"):
                for effect in effects:
                    add(f"sections or wording, {data}", f"{contrast}, learner {variant}: {effect}, {m}", WORDING, f"{data} > effects > {contrast}/{variant} > {m} > {effect}")
    for data, contrast in CONTRASTS:
        for effect in ("demand", "wording"):
            for choose, name in (("min", "smallest"), ("max", "largest")):
                add(f"sections or wording, {data}", f"{contrast}: {effect}, {name} of 24 settings, hit10", WORDING, f"{choose}: {data} > effects_at_every_setting > {contrast} > * > hit10 > {effect}")
        add(f"sections or wording, {data}", f"{contrast}: settings of 24 where sections matter more than wording, hit10", WORDING, f"positive: {data} > effects_at_every_setting > {contrast} > * > hit10 > demand_minus_wording")
    flat_cells = ("each asked section once", "natural, same size", "natural, all")
    for data, variant, demands in (("dhara", "tuned", flat_cells), ("articles", "adapter", flat_cells), ("ilsic", "tuned", ("court cases, 400", "natural, 400", "court cases, 2000", "natural, 2000"))):
        for demand in demands:
            for wording in ("citizen_wording", "synthetic_wording"):
                add(f"sections or wording, {data}", f"learner {variant} trained on {demand}, {wording.replace('_', ' ')}, hit10", WORDING, f"{data} > cells > {demand}/{variant} > {wording} > hit10 > value")
        add(f"sections or wording, {data}", "frozen encoder, hit10", WORDING, f"{data} > zero_shot > hit10")
    for variant in ("adapter", "move_only", "linear"):
        add("826 synthetic questions on topics chosen for citizens", f"learner {variant} minus frozen, hit10", WORDING, f"dhara > all_synthetic_questions > {variant} > hit10 > minus_baseline")
    add("sections or wording, ilsic", "fixed list, hit10", WORDING, "ilsic > question_blind > hit10 > value")
    for n in (50, 100, 400, 1600, 6465):
        add("sections or wording, ilsic", f"{n} answered questions, adapter, hit10", WORDING, f"ilsic > curve > {n} > adapter > hit10 > value")

    names = {"question_blind": "fixed list", "nearest_questions": "vote of the nearest answered questions", "move_only": "adapter, move only", "adapter": "adapter"}
    for b in BENCHMARKS:
        add("fixed list trained on equally many questions", f"{b}, hit10", BLIND, f"{b} > question_blind > matched > hit10")
        everything = f"{b} > by_training_size > all"
        add("four benchmarks", f"{b}: test questions", SEEN, f"{b} > questions")
        add("four benchmarks", f"{b}: frozen encoder, hit10", SEEN, f"{b} > zero_shot > hit10")
        add("four benchmarks", f"{b}: share of test questions whose section was answered before", SEEN, f"{everything} > answered_before")
        add("four benchmarks", f"{b}: the same share with 100 answered questions", SEEN, f"{b} > by_training_size > 100 > answered_before")
        for system, label in names.items():
            add("four benchmarks", f"{b}: {label}, hit10", SEEN, f"{everything} > {system}/hit10 > value")
            for part in ("gain", "gain_if_answered_before", "gain_if_never_answered"):
                add("four benchmarks", f"{b}: {label}, {part.replace('_', ' ')}, hit10", SEEN, f"{everything} > {system}/hit10 > {part}")
        for n in (25, 100):
            add("four benchmarks", f"{b}: adapter with {n} answered questions, gain, hit10", SEEN, f"{b} > by_training_size > {n} > adapter/hit10 > gain")
    for b in BENCHMARKS:
        add("same test question, other training set", f"{b}: test questions with a training question about the same section", REMOVAL, f"{b} > with_a_shared_section")
        add("same test question, other training set", f"{b}: training questions removed, median", REMOVAL, f"{b} > removed_median")
        for variant in ("adapter", "move_only"):
            for m in ("hit10", "ndcg10"):
                for name, label in (("all", "all training questions"), ("same_section", "without those about the same section"), ("random_others", "without as many random others"), ("nearest_others", "without as many of the most similar others")):
                    add("same test question, other training set", f"{b}: {names[variant]}, {label}, gain, {m}", REMOVAL, f"{b} > {variant} > {m} > {name} > gain")
                    add("same test question, other training set", f"{b}: {names[variant]} with default settings, {label}, gain, {m}", REMOVAL, f"{b} > default_settings > {variant} > {m} > {name} > gain")
                for name in ("random_others", "nearest_others"):
                    add("same test question, other training set", f"{b}: {names[variant]}, {name.replace('_', ' ')} removed minus same section removed, {m}", REMOVAL, f"{b} > {variant} > {m} > {name}_minus_same_section")
    without = {"all": "all training questions", "overlap_0.5": "without those of text overlap 0.5 or more", "overlap_0.3": "without those of text overlap 0.3 or more",
               "overlap_0.2": "without those of text overlap 0.2 or more", "closest_1": "without the closest one", "closest_5": "without the five closest"}
    for b in BENCHMARKS:
        add("closest training questions removed", f"{b}: median text overlap with the closest training question", CLOSE, f"{b} > median_overlap_with_the_closest_training_question")
        for condition, label in without.items():
            if condition.startswith("overlap"):
                add("closest training questions removed", f"{b}: {label}, share of test questions affected", CLOSE, f"{b} > {condition} > share_of_test_questions_affected")
            for m in ("hit10", "ndcg10"):
                add("closest training questions removed", f"{b}: adapter, {label}, gain, {m}", CLOSE, f"{b} > {condition} > {m} > gain")
    for condition, label in (("overlap_0.2", "text overlap 0.2 or more"), ("containment_0.4", "40% of the shorter text shared"), ("containment_0.3", "30% of the shorter text shared")):
        for b in BENCHMARKS:
            add("near copies removed, audit", f"{b}: adapter, without training questions of {label}, gain, hit10", AUDIT, f"copies > {b} > gain_hit10 > {condition}")
    for n in (400, 900):
        for variant in ("tuned", "adapter"):
            for effect in effects:
                add("sections or wording, ilsic, no question twice", f"{n} pairs, learner {variant}: {effect}, hit10", AUDIT, f"distinct > effects_hit10 > natural, {n} vs court cases, {n}/{variant} > {effect}")
    for design in ("dhara, 62 pairs", "ilsic, 400 pairs, frozen design", "ilsic, 2000 pairs, frozen design", "ilsic, 400 pairs, no question twice", "ilsic, 900 pairs, no question twice"):
        for variant in ("tuned", "adapter"):
            for part in ("wording_with_the_asked_sections", "wording_with_other_sections", "difference"):
                add("is wording worth more with the asked sections", f"{design}, learner {variant}: {part.replace('_', ' ')}, hit10", FOLLOWUP, f"interaction > {design} > {variant} > {part}")
        for part in ("smallest", "largest", "interval_above_zero"):
            add("is wording worth more with the asked sections", f"{design}, difference over 24 settings: {part.replace('_', ' ')}", FOLLOWUP, f"interaction > {design} > difference_at_every_setting > {part}")
    for system in ("frozen encoder", "fixed list of common sections", "vote of the nearest training questions", "adapter", "adapter, 709 training questions",
                   "adapter, training questions with cosine >= 0.95 removed", "adapter, training questions with cosine >= 0.91 removed"):
        for m in ("R@100", "R@200", "R@500", "MAP", "MRP"):
            add("BSARD with the metrics of its papers", f"{system}, {m}", PUBLISHED, f"bsard > ours > {system} > {m}")
    for system in ("frozen encoder", "vote of the nearest training questions", "adapter"):
        for m in ("R@10", "R@100", "R@200", "MRR@10"):
            add("STARD with the metrics of its paper", f"{system}, {m}", PUBLISHED, f"stard > ours > {system} > {m}")
    for system in ("zero_shot", "linear_popularity", "adapter"):
        add("development articles, 95, both views averaged", f"{SYSTEMS[system]}, hit10", REHEARSAL, f"mean_of_views > systems > {system} > hit10")
    for part in ("share_answered_before", "gain_if_answered_before", "gain_if_never_answered"):
        add("development articles, 95, both views averaged", f"{part.replace('_', ' ')}, hit10" if part != "share_answered_before" else "share with a section that answered one of the 480 questions", REHEARSAL, f"mean_of_views > adapter_gain_by_section > {part}")
    for c in ("adapter - zero_shot", "adapter - popularity_only", "adapter - question_blind", "adapter - linear_popularity", "adapter_newspapers - zero_shot"):
        for m in ("hit10", "ndcg10"):
            add("development articles, 95, both views averaged", f"{c}, {m}", REHEARSAL, f"mean_of_views > contrasts > {c} > {m}")
    return rows


def style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 8, "axes.linewidth": 0.6, "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    return plt


def legend(ax, entries: list[tuple[str, str, str]], **options) -> None:
    """Plain markers with labels; the default legend draws a stub of the error bar."""
    from matplotlib.lines import Line2D

    marks = [Line2D([], [], color=color, marker=marker, ls="none", ms=4 if marker == "D" else 5) for _, color, marker in entries]
    ax.legend(marks, [label for label, _, _ in entries], frameon=False, fontsize=7.5, handletextpad=0.2, borderaxespad=0.2, **options)


def save(fig, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(FIGURES / f"{name}.png", dpi=300, bbox_inches="tight")
    print(f"wrote {FIGURES / name}.pdf and .png")


def figure_wording(run: dict) -> None:
    """Effect of asking about the right sections and of citizen wording, with the range over all learner settings."""
    plt = style()
    fig, ax = plt.subplots(figsize=(3.15, 1.75))
    labels = ("Dhara, Bangla\n62 pairs", "ILSIC, English\n400 pairs", "ILSIC, English\n2,000 pairs")
    ax.axvline(0, color=MUTED, lw=0.8, zorder=1)
    for row, (data, contrast) in enumerate(CONTRASTS):
        tuned = run["results"][data]["effects"][f"{contrast}/tuned"]["hit10"]
        settings = run["results"][data]["effects_at_every_setting"][contrast].values()
        for effect, color, marker, shift in (("demand", BLUE, "o", -0.17), ("wording", ORANGE, "s", 0.17)):
            means = [e["hit10"][effect]["mean"] for e in settings]
            ax.plot([min(means), max(means)], [row + shift] * 2, color=color, lw=5, alpha=0.22, solid_capstyle="butt", zorder=2)
            e = tuned[effect]
            ax.errorbar(e["mean"], row + shift, xerr=[[e["mean"] - e["ci95"][0]], [e["ci95"][1] - e["mean"]]], color=color, marker=marker, ms=5, elinewidth=1.1,
                        markeredgecolor="white", markeredgewidth=0.6, ls="none", zorder=3)
    ax.set_yticks(range(3), labels)
    ax.set_ylim(2.5, -0.5)
    ax.tick_params(axis="y", colors=INK)
    ax.set_xlabel("Change in Hit@10")
    ax.xaxis.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    legend(ax, [("sections citizens ask about", BLUE, "o"), ("citizen wording", ORANGE, "s")], loc="lower center", bbox_to_anchor=(0.36, 1.0), ncol=2, columnspacing=1.0)
    save(fig, "wording_or_demand")
    plt.close(fig)


def figure_answered_before(seen: dict, removal: dict) -> None:
    """Gain of the adapter for the same test questions with three training sets."""
    plt = style()
    fig, ax = plt.subplots(figsize=(3.15, 2.2))
    names = {"dhara": "Dhara\nBangla", "ilsic": "ILSIC\nIndia", "stard": "STARD\nChina", "bsard": "BSARD\nBelgium"}
    ax.axhline(0, color=MUTED, lw=0.8, zorder=1)
    series = (("all", "all answered questions", MUTED, "D", -0.2), ("nearest_others", "similar questions on other sections removed", BLUE, "o", 0.0),
              ("same_section", "questions on the same section removed", ORANGE, "s", 0.2))
    for key, _, color, marker, shift in series:
        points = [removal["results"][b]["adapter"]["hit10"][key]["gain"] for b in names]
        error = [[p["mean"] - p["ci95"][0] for p in points], [p["ci95"][1] - p["mean"] for p in points]]
        ax.errorbar([i + shift for i in range(len(names))], [p["mean"] for p in points], yerr=error, ls="none", color=color, marker=marker, ms=4 if marker == "D" else 5,
                    elinewidth=1.1, markeredgecolor="white", markeredgewidth=0.6, zorder=3)
    shares = [seen["results"][b]["by_training_size"]["all"]["answered_before"]["mean"] for b in names]
    ax.set_xticks(range(len(names)), [f"{n}\n{100 * s:.0f}% before" for n, s in zip(names.values(), shares)])
    ax.set_xlim(-0.5, len(names) - 0.5)
    ax.set_ylabel("Change in Hit@10")
    ax.yaxis.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    legend(ax, [(label, color, marker) for _, label, color, marker, _ in series], loc="lower left", bbox_to_anchor=(-0.02, 1.0), labelspacing=0.25)
    save(fig, "answered_before")
    plt.close(fig)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    runs = {name: load(name) for name in (ADAPTER, WORDING, BLIND, SEEN, REMOVAL, CLOSE, REHEARSAL, PUBLISHED, AUDIT, FOLLOWUP)}
    for name, run in runs.items():
        if run is None:
            print(f"{name}.json is missing; its rows are left out")
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    with TABLE.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["group", "number", "value", "ci_low", "ci_high", "run", "path"])
        count = 0
        for group, label, name, path in wanted():
            if runs[name] is not None:
                entry = pick(runs[name], path)
                writer.writerow([group, label, f"{entry['mean']:.4f}", *([f"{x:.4f}" for x in entry["ci95"]] or ["", ""]), name, path])
                count += 1
    print(f"wrote {TABLE} with {count} rows")
    if runs[WORDING]:
        figure_wording(runs[WORDING])
    if runs[SEEN] and runs[REMOVAL]:
        figure_answered_before(runs[SEEN], runs[REMOVAL])


if __name__ == "__main__":
    main()
