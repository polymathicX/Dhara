"""Fuse frozen BGE and Gemma rankings and evaluate a shortlist reranker."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import time
from pathlib import Path

import numpy as np

DATA = Path("data/processed")
BGE = Path("models/index_bge_m3_acttitle_v1")
CACHE = Path("results/runs/bge_acttitle_candidates_v1.json")
NEMOTRON = ("nvidia/Nemotron-3.5-Rerank-1B-BF16", "d92998e5f2759b9668c592dc1a7bd41fc8448ef6")
QWEN = ("Qwen/Qwen3-Reranker-0.6B", "e61197ed45024b0ed8a2d74b80b4d909f1255473")


def load_benchmark():
    spec = importlib.util.spec_from_file_location("benchmark", Path(__file__).with_name("78_unified_benchmark.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def provision_top(chunks: list[str], mapping: dict[str, str], k: int = 100) -> list[str]:
    seen = set()
    output = []
    for chunk in chunks:
        provision = mapping[chunk]
        if provision not in seen:
            seen.add(provision)
            output.append(chunk)
            if len(output) == k:
                break
    return output


def fuse(left: list[str], right: list[str], mapping: dict[str, str]) -> list[str]:
    """Reciprocal rank fusion over provisions; retain the better-ranked chunk."""
    scores, best = {}, {}
    for candidates in (left, right):
        for rank, chunk in enumerate(candidates, 1):
            provision = mapping[chunk]
            scores[provision] = scores.get(provision, 0.0) + 1.0 / (60 + rank)
            if provision not in best or rank < best[provision][0]:
                best[provision] = (rank, chunk)
    return [best[p][1] for p in sorted(scores, key=lambda p: (-scores[p], best[p][0], p))]


def document(row: dict) -> str:
    return " | ".join(str(v) for v in (row.get("act_title_bn") or row.get("act_title_en"),
                                      row.get("provision_no_ascii"), row.get("provision_title_bn"),
                                      row.get("text_bn")) if v)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-bge", action="store_true")
    parser.add_argument("--gemma-index", type=Path)
    parser.add_argument("--reranker", choices=["auto", "nemotron", "qwen"], default="auto")
    parser.add_argument("--depth", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--run-id", default="hybrid_rerank_v1")
    args = parser.parse_args()
    bench = load_benchmark()
    corpus_path, probes_path = DATA / "corpus_v1.jsonl", DATA / "probe_questions_v2.jsonl"
    corpus, probes = bench.Corpus(corpus_path), bench.read_jsonl(probes_path)
    input_hashes = {p.name: sha(p) for p in (corpus_path, probes_path)}
    qids = [p["qid"] for p in probes]
    if args.prepare_bge:
        ranked, _, _, _ = bench.dense_rankings(BGE, "probe_query_v2.npy")
        reference = json.loads(Path("results/runs/unified_benchmark_v1.json").read_text(encoding="utf-8"))
        reproduced = bench.score_queries(ranked, probes, corpus)
        assert all(a["rank_sec"] == b["rank_sec"] and a["qid"] == b["qid"] for a, b in zip(reproduced, reference["per_query"]["acttitle"]))
        cache = {"inputs_sha256": input_hashes, "index_manifest": json.loads((BGE / "manifest.json").read_text()),
                 "index_sha256": {name: sha(BGE / name) for name in ("embeddings.npy", "chunk_ids.json", "probe_query_v2.npy")},
                 "ranked_chunks": {q: provision_top(r, corpus.prov) for q, r in zip(qids, ranked)}}
        with CACHE.open("x", encoding="utf-8") as stream:
            json.dump(cache, stream, ensure_ascii=False)
        print("Wrote verified BGE candidate cache", CACHE)
        return

    if args.gemma_index is None or not 1 <= args.depth <= 200 or args.batch_size < 1:
        parser.error("Provide --gemma-index, depth 1–200, and a positive batch size")
    cache = json.loads(CACHE.read_text(encoding="utf-8"))
    gemma_manifest = json.loads((args.gemma_index / "manifest.json").read_text(encoding="utf-8"))
    assert cache["inputs_sha256"] == input_hashes
    assert all(gemma_manifest["inputs_sha256"][k] == v for k, v in input_hashes.items())
    assert set(cache["ranked_chunks"]) == set(qids)
    raw, _, _, _ = bench.dense_rankings(args.gemma_index, "probe_query_v2.npy")
    gemma = [provision_top(r, corpus.prov) for r in raw]
    bge = [cache["ranked_chunks"][q] for q in qids]
    fused = [fuse(a, b, corpus.prov) for a, b in zip(bge, gemma)]
    docs = {r["chunk_id"]: document(r) for r in bench.read_jsonl(corpus_path)}

    import torch
    from sentence_transformers import CrossEncoder
    import sentence_transformers
    import transformers

    if not torch.cuda.is_available():
        raise RuntimeError("Select a Colab GPU runtime.")
    native_bf16 = torch.cuda.get_device_capability()[0] >= 8
    choice = args.reranker if args.reranker != "auto" else ("nemotron" if native_bf16 else "qwen")
    if choice == "nemotron" and not native_bf16:
        raise RuntimeError("Nemotron's documented hardware is Ampere or newer. Use --reranker qwen on T4.")
    model_id, revision = NEMOTRON if choice == "nemotron" else QWEN
    dtype = "bfloat16" if native_bf16 else "float16"
    config = {"model": model_id, "revision": revision, "dtype": dtype, "max_length": 768,
              "batch_size": args.batch_size, "depth": args.depth, "rrf_k": 60,
              "input_sha256": input_hashes, "gemma_manifest": gemma_manifest,
              "bge_cache_sha256": sha(CACHE), "torch": torch.__version__,
              "transformers": transformers.__version__, "sentence_transformers": sentence_transformers.__version__,
              "gpu": torch.cuda.get_device_name(0)}
    output = Path("results/runs") / f"{args.run_id}_{choice}"
    output.mkdir(parents=True, exist_ok=True)
    config_path = output / "manifest.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise RuntimeError("Rerank configuration changed; choose a new run ID.")
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    print("Reranker:", model_id, "GPU:", config["gpu"], flush=True)
    model = CrossEncoder(model_id, revision=revision, device="cuda", max_length=768,
                         trust_remote_code=choice == "nemotron",
                         model_kwargs={"dtype": dtype, "attn_implementation": "sdpa"})
    reranked, saved_scores = [], []
    started = time.monotonic()
    for i, (p, ranking) in enumerate(zip(probes, fused)):
        shortlist = ranking[:args.depth]
        target = output / f"query_{i:04d}.json"
        if target.exists():
            record = json.loads(target.read_text(encoding="utf-8"))
            assert record["qid"] == p["qid"] and record["candidates"] == shortlist
        else:
            pairs = [(p["question_bn"], docs[c]) for c in shortlist]
            scores = np.asarray(model.predict(pairs, batch_size=args.batch_size, show_progress_bar=False,
                                             activation_fn=torch.nn.Identity()), dtype=np.float32).reshape(-1)
            if scores.shape != (len(shortlist),) or not np.isfinite(scores).all():
                raise RuntimeError(f"Invalid reranker output for {p['qid']}")
            record = {"qid": p["qid"], "candidates": shortlist, "scores": scores.tolist()}
            temp = target.with_suffix(".tmp")
            temp.write_text(json.dumps(record), encoding="utf-8")
            temp.replace(target)
        scores = np.asarray(record["scores"])
        ranked = [shortlist[j] for j in np.argsort(-scores, kind="stable")]
        reranked.append(ranked + ranking[args.depth:])
        saved_scores.append(record)
        if (i + 1) % 10 == 0 or i == 0:
            print(f"Reranked {i+1}/{len(probes)} questions ({time.monotonic()-started:.0f}s)", flush=True)

    systems = {"bge_acttitle": bge, "gemma2": gemma, "rrf": fused, f"rrf_{choice}": reranked}
    per_query = {name: bench.score_queries(r, probes, corpus) for name, r in systems.items()}
    dev = {r["qid"] for r in bench.read_jsonl(DATA / "dev_retrieval_v4.jsonl")}
    test = {r["qid"] for r in bench.read_jsonl(DATA / "test_retrieval_v4.jsonl")}
    populations = {"all480": set(qids), "dev36": dev, "test36": test, "heldout72": dev | test}
    aggregate = {}
    for name, records in per_query.items():
        aggregate[name] = {}
        for pop, members in populations.items():
            for language in ("all", "english", "bengali", "mixed"):
                subset = [r for r in records if r["qid"] in members and (language == "all" or r["lang_tag"] == language)]
                if not subset:
                    continue
                key = pop if language == "all" else f"{pop}|{language}"
                values = [bench.query_vector(r, name) for r in subset]
                aggregate[name][key] = {"n": len(subset), **{m: float(np.mean([v[m] for v in values])) for m in bench.METRICS}}
    # The whole union and rerank shortlist have different candidate budgets.
    coverage = [{"qid": p["qid"], "union_size": len(ranking),
                 "union_hit": bool(set(p["gold_provision_ids"]) & {corpus.prov[c] for c in ranking}),
                 "shortlist_hit": bool(set(p["gold_provision_ids"]) & {corpus.prov[c] for c in ranking[:args.depth]})}
                for p, ranking in zip(probes, fused)]
    report = {"config": config, "aggregates": aggregate, "per_query": per_query,
              "coverage": coverage, "reranker_scores": saved_scores,
              "note": "Legacy labels. Fixed RRF and shortlist depth; reranked head followed by unchanged RRF tail. R@k denotes Hit@k."}
    (output / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Completed", output, flush=True)


if __name__ == "__main__":
    main()
