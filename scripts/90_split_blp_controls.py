"""Assign published controls to provision-disjoint groups for future variants."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import sklearn
from sklearn.model_selection import StratifiedGroupKFold


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mapping", type=Path, default=Path("data/processed/mahadi_control_provision_map_v1.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("results/runs/blp_control_group_split_v1.json"))
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.mapping.read_text(encoding="utf-8").splitlines()]
    mapped = sorted((row for row in rows if row["mapping_status"] == "mapped"), key=lambda row: row["item_id"])
    assert len(mapped) == len({row["item_id"] for row in mapped}) == 132
    assert all(len(row["provision_ids"]) == 1 for row in mapped)
    seed = 20261222
    folds = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
    evaluation, development = next(folds.split(
        mapped, [row["language"] for row in mapped], [row["provision_ids"][0] for row in mapped]
    ))
    partitions = {"development": [mapped[i] for i in development],
                  "future_evaluation": [mapped[i] for i in evaluation]}
    summaries = {}
    for name, members in partitions.items():
        summaries[name] = {
            "item_ids": [row["item_id"] for row in members],
            "n_items": len(members),
            "languages": dict(Counter(row["language"] for row in members)),
            "acts": dict(sorted(Counter(row["act"] for row in members).items())),
            "provision_ids": sorted({p for row in members for p in row["provision_ids"]}),
            "n_v6_positive_provision_exposed": sum(row["source_provision_seen_by_v6_training"] for row in members),
        }
    assert not set(summaries["development"]["provision_ids"]) & set(summaries["future_evaluation"]["provision_ids"])
    assert not set(summaries["development"]["item_ids"]) & set(summaries["future_evaluation"]["item_ids"])
    assert sum(part["n_items"] for part in summaries.values()) == len(mapped)
    report = {
        "built_by": "scripts/90_split_blp_controls.py",
        "mapping_sha256": hashlib.sha256(args.mapping.read_bytes()).hexdigest(),
        "seed": seed,
        "scikit_learn_version": sklearn.__version__,
        "method": "First held fold for development, remaining folds for future evaluation. Stratified by stem language, grouped by designated provision, sorted by item ID. No retrieval outputs used.",
        "status": "proposed_group_assignment_pending_eligibility_and_near_duplicate_review",
        "limitations": "All 132 original stems were already evaluated with a fixed BGE baseline. The assignment protects development of future question variants and interventions; it does not restore an unseen original test. Group semantic near-duplicates across sources before the final freeze.",
        "partitions": summaries,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    for name, part in summaries.items():
        print(name, part["n_items"], part["languages"], "provisions", len(part["provision_ids"]))
    print("Saved", args.out)


if __name__ == "__main__":
    main()
