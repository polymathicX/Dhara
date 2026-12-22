"""Measure the relevance-label ceilings for the saved hybrid shortlist."""
import json
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def main() -> None:
    data = Path("data/processed")
    source = Path("results/hybrid_rerank_v1_qwen_results/results.json")
    run = json.loads(source.read_text(encoding="utf-8"))
    probes = {r["qid"]: r for r in read_jsonl(data / "probe_questions_v2.jsonl")}
    mapping = {r["chunk_id"]: r["provision_id"] for r in read_jsonl(data / "corpus_v1.jsonl")}
    coverage = {r["qid"]: r for r in run["coverage"]}
    ranks = {r["qid"]: r["rank_sec"] for r in run["per_query"]["rrf"]}
    rows = []
    for record in run["reranker_scores"]:
        qid = record["qid"]
        q = probes[qid]
        gold = set(q["gold_provision_ids"])
        available = len(gold & {mapping[c] for c in record["candidates"]})
        assert coverage[qid]["shortlist_hit"] == bool(available)
        rows.append({"qid": qid, "language": q["lang_tag"], "gold_count": len(gold),
                     "shortlist_gold_count": available, "union_hit": coverage[qid]["union_hit"],
                     "shortlist_hit": bool(available), "top10_hit": ranks[qid] is not None and ranks[qid] <= 10,
                     "oracle_shortlist_recall10": min(available, 10) / len(gold),
                     "oracle_corpus_precision10": min(len(gold), 10) / 10})
    assert len(rows) == len(probes) == 480
    summary = {}
    for tag in ("all", "english", "bengali", "mixed"):
        sub = [r for r in rows if tag == "all" or r["language"] == tag]
        n = len(sub)
        summary[tag] = {"n": n, "union_hits": sum(r["union_hit"] for r in sub),
                        "shortlist_hits": sum(r["shortlist_hit"] for r in sub),
                        "top10_hits": sum(r["top10_hit"] for r in sub),
                        "all_gold_in_shortlist": sum(r["gold_count"] == r["shortlist_gold_count"] for r in sub),
                        "mean_gold_count": sum(r["gold_count"] for r in sub) / n,
                        "oracle_shortlist_recall10": sum(r["oracle_shortlist_recall10"] for r in sub) / n,
                        "oracle_corpus_precision10": sum(r["oracle_corpus_precision10"] for r in sub) / n}
    out = Path("results/runs/retrieval_ceiling_v1.json")
    with out.open("x", encoding="utf-8") as stream:
        json.dump({"built_by": "scripts/85_retrieval_ceiling.py", "source": str(source), "summary": summary,
                   "note": "Oracle ceilings under current incomplete legacy relevance judgments; exact ten distinct returned provisions assumed for P@10."}, stream, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
