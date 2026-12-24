"""Score reviewed question variants for the BLP cue study (protocol v2).

    python scripts/97_run_cue_study.py --variants data/interim/blp_2027/control_dev_variants_v1.jsonl \
        --partition development --run-id cue_study_dev_v1

One JSONL row per item and condition; the fields are in configs/blp_cue_study_v2.json.
The script refuses to run rather than produce a misleading number when:

- the evaluation partition is requested before the protocol says `method_locked`
- a variant that must be identifier-free names an Act or section
- an item changes its designated provisions between conditions
- a row has not been reviewed (override with --allow-draft for toy input)

It writes ranks, paired contrasts with cluster-bootstrap intervals, and Holm-adjusted
p-values for the primary contrasts. Question text never enters the output.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

METRICS = ("nDCG@10", "R@1", "R@10", "R@100", "Recall@10", "ActR@10")


def import_script(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate(rows: list[dict], config: dict, partition: str, allow_draft: bool, names_identifier) -> list[dict]:
    """Return the rows to score, or raise ValueError naming the first problem."""
    if partition == "future_evaluation" and not config["method_locked"]:
        raise ValueError("future_evaluation is reserved until method_locked is true in the protocol")
    kept, seen, gold = [], set(), {}
    for row in rows:
        missing = [f for f in config["variant_record"]["required"] if f not in row]
        if missing:
            raise ValueError(f"{row.get('item_id')}: missing {missing}")
        if row["partition"] != partition or row["review_status"] == "rejected":
            continue
        key = (row["item_id"], row["condition"])
        if row["condition"] not in config["conditions"]:
            raise ValueError(f"{key}: unknown condition")
        if key in seen:
            raise ValueError(f"{key}: duplicate row")
        if row["review_status"] != "reviewed" and not allow_draft:
            raise ValueError(f"{key}: not reviewed")
        if row["condition"] in config["identifier_free_conditions"] and names_identifier(row["question"]):
            raise ValueError(f"{key}: names an Act or section")
        if gold.setdefault(row["item_id"], sorted(row["gold_provision_ids"])) != sorted(row["gold_provision_ids"]):
            raise ValueError(f"{key}: designated provisions differ between conditions")
        seen.add(key)
        kept.append(row)
    if not kept:
        raise ValueError(f"no rows for partition {partition}")
    return kept


def paired(scores: dict, clusters: dict, a: str, b: str, metric: str, bootstrap) -> dict | None:
    """Difference a - b over the items that have both conditions."""
    items = sorted(i for i, c in scores.items() if a in c and b in c)
    if not items:
        return None
    diff = np.array([scores[i][a][metric] - scores[i][b][metric] for i in items])
    return bootstrap(diff, [clusters[i] for i in items])


def sign_flip_p(scores: dict, clusters: dict, a: str, b: str, metric: str, draws: int = 20_000) -> float | None:
    """Two-sided paired randomization test that flips whole clusters."""
    totals = defaultdict(float)
    for item, conditions in scores.items():
        if a in conditions and b in conditions:
            totals[clusters[item]] += conditions[a][metric] - conditions[b][metric]
    if not totals:
        return None
    values = np.array([totals[c] for c in sorted(totals)])
    flips = np.random.default_rng(0).choice([-1.0, 1.0], (draws, len(values)))
    return float((1 + (np.abs(flips @ values) >= abs(values.sum()) - 1e-12).sum()) / (draws + 1))


def holm(p_values: dict[str, float]) -> dict[str, float]:
    adjusted, running = {}, 0.0
    for rank, (name, p) in enumerate(sorted(p_values.items(), key=lambda kv: kv[1])):
        running = max(running, min(1.0, p * (len(p_values) - rank)))
        adjusted[name] = running
    return adjusted


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/blp_cue_study_v2.json"))
    parser.add_argument("--variants", type=Path, required=True)
    parser.add_argument("--partition", choices=("toy", "development", "future_evaluation"), required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--allow-draft", action="store_true")
    parser.add_argument("--skip-bm25", action="store_true")
    args = parser.parse_args()
    out = Path("results/runs") / f"{args.run_id}.json"
    if out.exists():
        raise FileExistsError(f"Frozen output exists: {out}. Choose a new --run-id.")

    pilot = import_script("pilot", "94_question_shape_pilot.py")
    bench = import_script("benchmark", "78_unified_benchmark.py")
    hybrid = import_script("hybrid", "83_hybrid_rerank.py")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    rows = validate(bench.read_jsonl(args.variants), config, args.partition, args.allow_draft,
                    lambda t: bool(pilot.ACT.search(t) or pilot.SECTION.search(t)))
    corpus_sha = hybrid.sha(bench.CORPUS)
    if corpus_sha != config["corpus_sha256"]:
        raise ValueError("corpus does not match the protocol")
    corpus = bench.Corpus(bench.CORPUS)
    unknown = {g for r in rows for g in r["gold_provision_ids"]} - corpus.act.keys()
    if unknown:
        raise ValueError(f"designated provisions not in corpus: {sorted(unknown)}")
    probes = [{"qid": r["item_id"], "lang_tag": r["condition"], "question_bn": r["question"],
               "gold_provision_ids": r["gold_provision_ids"]} for r in rows]

    import torch
    from sentence_transformers import SentenceTransformer

    dense = config["retrievers"]["dense"]
    torch.set_num_threads(8)
    model = SentenceTransformer(dense["model"], device="cpu", revision=dense["revision"], local_files_only=True)
    model.max_seq_length = dense["max_seq_length"]
    texts = [dense["query_template"].format(question=p["question_bn"]) for p in probes]
    truncated = sum(len(model.tokenizer(t)["input_ids"]) > dense["max_seq_length"] for t in texts)
    queries = model.encode(texts, batch_size=16, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    del model
    index = Path(dense["index"])
    docs = np.load(index / "embeddings.npy").astype(np.float32)
    ids = json.loads((index / "chunk_ids.json").read_text(encoding="utf-8"))
    depth = pilot.DEPTH
    keep = config["budgets"]["candidate_provisions"]
    ranked = []
    for score in queries @ docs.T:
        top = np.argpartition(score, -depth)[-depth:]
        ranked.append(hybrid.provision_top([ids[j] for j in top[np.argsort(-score[top], kind="stable")]], corpus.prov, keep))
    systems = {"bge_m3": ranked}
    if not args.skip_bm25:
        systems["bm25"] = bench.bm25_rankings(probes, config["retrievers"]["bm25"]["k1"], config["retrievers"]["bm25"]["b"])

    clusters = {r["item_id"]: r["cluster_id"] for r in rows}
    report = {"run_id": args.run_id, "built_by": "scripts/97_run_cue_study.py", "protocol": config["protocol_id"],
              "protocol_sha256": hybrid.sha(args.config), "variants_sha256": hybrid.sha(args.variants), "corpus_sha256": corpus_sha,
              "index_sha256": hybrid.sha(index / "embeddings.npy"), "partition": args.partition, "drafts_allowed": args.allow_draft,
              "n_items": len(clusters), "n_clusters": len(set(clusters.values())), "truncated_queries": truncated, "systems": {}}
    contrasts = [tuple(c) for c in config["primary_contrasts"] + config["secondary_contrasts"]]
    for system, rankings in systems.items():
        per_query = bench.score_queries(rankings, probes, corpus)
        scores = defaultdict(dict)
        for row, result in zip(rows, per_query):
            scores[row["item_id"]][row["condition"]] = bench.query_vector(result, system)
        by_condition = {c: {"n": sum(c in s for s in scores.values()),
                            **{m: round(float(np.mean([s[c][m] for s in scores.values() if c in s])), 4) for m in METRICS}}
                        for c in config["conditions"] if any(c in s for s in scores.values())}
        effects = {f"{a} - {b}": {m: paired(scores, clusters, a, b, m, pilot.cluster_bootstrap) for m in METRICS}
                   for a, b in contrasts if paired(scores, clusters, a, b, METRICS[0], pilot.cluster_bootstrap)}
        endpoint = config["primary_endpoint"]
        raw = {f"{a} - {b}": sign_flip_p(scores, clusters, a, b, endpoint) for a, b in map(tuple, config["primary_contrasts"])}
        raw = {k: p for k, p in raw.items() if p is not None}
        report["systems"][system] = {
            "conditions": by_condition, "contrasts": effects, "primary_p_raw": raw, "primary_p_holm": holm(raw),
            "per_query": [{**{k: v for k, v in r.items() if k != "lang_tag"}, "condition": r["lang_tag"]} for r in per_query]}
        print(system, json.dumps(by_condition), json.dumps(report["systems"][system]["primary_p_holm"]), sep="\n")
    with out.open("x", encoding="utf-8", newline="\n") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=1)
    print("Saved", out)


if __name__ == "__main__":
    main()
