"""Where does the citizen/control retrieval gap come from? Seconds, no model.

    python scripts/95_gap_decomposition.py

Reuses the frozen per-question ranks of the same encoder and index (BGE-M3 zero
shot, Act-title documents) on two populations: 480 legacy citizen questions and
132 published control stems. It holds candidate explanations fixed one at a time:
document language, number of designated references, the Acts involved, and
whether the question names an Act or section. It then checks the citizen labels
against the sections that the published advocate replies cite.

Descriptive and exploratory. The populations contain different questions, so a
stratum that keeps the gap rules an explanation out; it does not prove a cause.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
B = 10_000


def import_script(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def hit(row: dict, field: str, k: int) -> float:
    return float(row[field] is not None and row[field] <= k)


def boot_means(values: list[float], clusters: list[str], rng) -> np.ndarray:
    names = sorted(set(clusters))
    where = {c: i for i, c in enumerate(names)}
    idx = np.array([where[c] for c in clusters])
    total, count = np.bincount(idx, values), np.bincount(idx)
    draws = rng.integers(0, len(names), (B, len(names)))
    return total[draws].sum(1) / count[draws].sum(1)


def ci(draws: np.ndarray) -> list[float]:
    return [round(float(x), 4) for x in np.quantile(draws, [0.025, 0.975])]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("results/runs/gap_decomposition_v1.json"))
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"Frozen output exists: {args.out}. Choose a new --out.")
    pilot = import_script("pilot", "94_question_shape_pilot.py")
    bench = import_script("benchmark", "78_unified_benchmark.py")

    lang, act = {}, {}
    for r in bench.read_jsonl(bench.CORPUS):
        lang[r["provision_id"]], act[r["provision_id"]] = r["language"], r["act_id"]
    probes = bench.read_jsonl(bench.PROBES)
    ranks = json.loads(Path("results/runs/unified_benchmark_v1.json").read_text(encoding="utf-8"))["per_query"]["acttitle"]
    ranks = {r["qid"]: r for r in ranks}
    base = {r["qid"]: r for r in json.loads(pilot.CONTROL_RUN.read_text(encoding="utf-8"))["per_query"]["direct_bge"]}
    stems = {r["item_id"]: r["question_stem"] for r in json.loads(pilot.CONTROL.read_text(encoding="utf-8"))}
    mapped = [r for r in bench.read_jsonl(pilot.MAPPING) if r["mapping_status"] == "mapped"]
    control_acts = {act[r["provision_ids"][0]] for r in mapped}

    def names(text: str) -> bool:
        return bool(pilot.ACT.search(text) or pilot.SECTION.search(text))

    # (rank row, bootstrap cluster): source case for citizens, designated provision for controls
    def citizens(keep) -> list[tuple[dict, str]]:
        return [(ranks[p["qid"]], p["qid"].rsplit("_", 1)[0]) for p in probes if keep(p)]

    def controls(keep) -> list[tuple[dict, str]]:
        return [(base[r["item_id"]], r["provision_ids"][0]) for r in mapped if keep(r)]

    english = lambda p: all(lang[g] == "english" for g in p["gold_provision_ids"])  # noqa: E731
    single = lambda p: len(p["gold_provision_ids"]) == 1  # noqa: E731
    strata = {
        "control_bangla": controls(lambda r: r["language"] == "Bangla"),
        "control_bangla_no_identifier": controls(lambda r: r["language"] == "Bangla" and not names(stems[r["item_id"]])),
        "control_english": controls(lambda r: r["language"] == "English"),
        "citizen_all": citizens(lambda p: True),
        "citizen_no_identifier": citizens(lambda p: not names(p["question_bn"])),
        "citizen_english_only_target": citizens(english),
        "citizen_english_only_single_reference": citizens(lambda p: english(p) and single(p)),
        "citizen_all_references_in_control_acts": citizens(lambda p: all(act[g] in control_acts for g in p["gold_provision_ids"])),
        "citizen_shortest_third_english_only": citizens(lambda p: english(p) and len(p["question_bn"].split()) <= 51),
    }
    rng = np.random.default_rng(0)
    table, draws = {}, {}
    for name, rows in strata.items():
        clusters = [c for _, c in rows]
        table[name] = {"n": len(rows), "clusters": len(set(clusters))}
        for metric, field, k in (("Hit@10", "rank_sec", 10), ("Hit@100", "rank_sec", 100), ("ActHit@10", "rank_act", 10)):
            values = [hit(r, field, k) for r, _ in rows]
            draws[name, metric] = boot_means(values, clusters, rng)
            table[name][metric] = {"value": round(float(np.mean(values)), 4), "ci95": ci(draws[name, metric])}
        found = [r for r, _ in rows if hit(r, "rank_act", 10)]
        table[name]["Hit@10_given_ActHit@10"] = round(float(np.mean([hit(r, "rank_sec", 10) for r in found])), 4)
    gaps = {f"control_bangla - {n}": {m: {"delta": round(table["control_bangla"][m]["value"] - table[n][m]["value"], 4),
                                          "ci95": ci(draws["control_bangla", m] - draws[n, m])} for m in ("Hit@10", "ActHit@10")}
            for n in strata if n.startswith("citizen")}

    # label check: sections named by the published reply versus the legacy label
    by_qid = {p["qid"]: p for p in probes}
    cited = [r for r in bench.read_jsonl(Path("data/processed/citizen_reply_citations_v1.jsonl")) if r["qid"] in by_qid]
    audit = []
    for r in cited:
        gold, ref = set(by_qid[r["qid"]]["gold_provision_ids"]), set(r["cited_provision_ids"])
        top = ranks[r["qid"]]["retrieved_provisions"][:10]
        audit.append({"qid": r["qid"], "section_overlap": bool(gold & ref), "all_cited_sections_labelled": ref <= gold,
                      "act_overlap": bool({act[g] for g in gold} & {act[g] for g in ref}),
                      "hit10_legacy_label": bool(gold & set(top)), "hit10_cited_section": bool(ref & set(top))})
    keys = [k for k in audit[0] if k != "qid"]
    label_check = {"n": len(audit), **{k: sum(a[k] for a in audit) for k in keys}}

    report = {"run_id": args.out.stem, "built_by": "scripts/95_gap_decomposition.py", "status": "exploratory_descriptive",
              "notes": "Hit@k is any-hit. Clusters are source cases (citizen) and designated provisions (control). Reply "
                       "citations were extracted with AI assistance and await a human check. Annotators could read the "
                       "replies, so label_check measures consistency, not independent agreement.",
              "control_target_languages": sorted({lang[r["provision_ids"][0]] for r in mapped}),
              "control_acts": sorted(control_acts), "strata": table, "gaps": gaps, "label_check": label_check, "label_rows": audit}
    with args.out.open("x", encoding="utf-8", newline="\n") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=1)
    for name, row in table.items():
        print(f"{name:42s} n={row['n']:3d}", *(f"{m}={row[m]['value']:.3f} {row[m]['ci95']}" for m in ("Hit@10", "ActHit@10")),
              f"within-Act={row['Hit@10_given_ActHit@10']:.3f}")
    print(json.dumps(gaps), json.dumps(label_check), sep="\n")


if __name__ == "__main__":
    main()
