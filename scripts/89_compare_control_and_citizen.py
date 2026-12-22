"""Descriptive overlap checks between the citizen and external citation sets."""
import collections
import json
from pathlib import Path


def read_json(path: str):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path: str):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def metrics(rows: list[dict]) -> dict:
    n = len(rows)
    return {"n": n, "hit10": sum(r["rank_sec"] is not None and r["rank_sec"] <= 10 for r in rows) / n,
            "hit100": sum(r["rank_sec"] is not None and r["rank_sec"] <= 100 for r in rows) / n,
            "ndcg10": sum(r["ndcg10"] for r in rows) / n} if n else {"n": 0}


def main() -> None:
    mappings = [r for r in read_jsonl("data/processed/mahadi_control_provision_map_v1.jsonl") if r["mapping_status"] == "mapped" and r["language"] == "Bangla"]
    act = {}
    with Path("data/processed/corpus_v1.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            act[row["provision_id"]] = row["act_id"]
    external_provisions = {m["provision_ids"][0] for m in mappings}
    control_acts = {act[p] for p in external_provisions}
    citizen = [r for r in read_jsonl("data/processed/probe_questions_v2.jsonl")
               if len(r["gold_provision_ids"]) == 1 and act[r["gold_provision_ids"][0]] in control_acts]
    common_acts = {act[r["gold_provision_ids"][0]] for r in citizen}
    exact_citizen = [r for r in citizen if r["gold_provision_ids"][0] in external_provisions]
    shared_provisions = {r["gold_provision_ids"][0] for r in exact_citizen}
    natural_ranks = {r["qid"]: r for r in read_json("results/runs/unified_benchmark_v1.json")["per_query"]["acttitle"]}
    external_ranks = {r["qid"]: r for r in read_json("results/runs/mahadi_control_baseline_v1.json")["per_query"]["direct_bge"]}
    summary = {"built_by": "scripts/89_compare_control_and_citizen.py",
               "citizen_single_provision_common_acts": metrics([natural_ranks[r["qid"]] for r in citizen]),
               "external_bangla_common_acts": metrics([external_ranks[r["item_id"]] for r in mappings if act[r["provision_ids"][0]] in common_acts]),
               "citizen_exact_reference_overlap": metrics([natural_ranks[r["qid"]] for r in exact_citizen]),
               "external_bangla_exact_reference_overlap": metrics([external_ranks[r["item_id"]] for r in mappings if r["provision_ids"][0] in shared_provisions]),
               "shared_provision_count": len(shared_provisions),
               "citizen_counts_by_act": dict(collections.Counter(act[r["gold_provision_ids"][0]] for r in citizen)),
               "note": "Legacy descriptive checks only. Different question origins, annotation processes, topics and distributions. Very small matching subsets; no causal estimate or significance claim."}
    with Path("results/runs/citation_control_comparison_v1.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
