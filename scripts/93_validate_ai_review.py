"""Check integrity of the provisional citation review and its source artifacts."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New validation result path")
    args = parser.parse_args()
    data = Path("data/processed")
    paths = {"review": data / "annotation_ai_review_v1.jsonl",
             "gold": data / "gold_verified_v3.jsonl",
             "corpus": data / "corpus_v1.jsonl"}
    rows = [json.loads(line) for line in paths["review"].read_text(encoding="utf-8").splitlines()]
    with paths["gold"].open(encoding="utf-8") as stream:
        gold = {row["qid"]: row for row in map(json.loads, stream)}
    wanted = {match["provision_id"] for row in rows for match in row["citation_matches"]}
    with paths["corpus"].open(encoding="utf-8") as stream:
        found = {row["provision_id"] for row in map(json.loads, stream) if row["provision_id"] in wanted}
    assert len({row["qid"] for row in rows}) == len(rows)
    assert found == wanted
    missing = []
    for row in rows:
        assert row["qid"] in gold
        assert row["expert_verified"] is False
        assert row["eligible_as_expert_gold"] is False
        assert row["legacy_labels_visible"] is True
        assert row["status"] == "provisional_requires_domain_review"
        for match in row["citation_matches"]:
            if match["provision_id"] not in gold[row["qid"]]["relevant_provision_ids"]:
                missing.append({"qid": row["qid"], "provision_id": match["provision_id"]})
    summary = {
        "built_by": "scripts/93_validate_ai_review.py",
        "review_date": "2026-12-21",
        "n_review_rows": len(rows),
        "n_citation_matches": sum(len(row["citation_matches"]) for row in rows),
        "citation_matches_absent_from_legacy_qrels": missing,
        "n_expert_verified": 0,
        "legal_correctness_validated": False,
        "selection_is_random": False,
        "source_inputs_sha256": {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps(summary, ensure_ascii=True))


if __name__ == "__main__":
    main()
