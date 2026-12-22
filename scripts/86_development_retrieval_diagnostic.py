"""Development-only translation and Act routing diagnostics using the cached BGE index."""
from __future__ import annotations

import gc
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

DATA = Path("data/processed")
INDEX = Path("models/index_bge_m3_acttitle_v1")


def import_script(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    bench = import_script("benchmark", "78_unified_benchmark.py")
    hybrid = import_script("hybrid", "83_hybrid_rerank.py")
    all_probes = bench.read_jsonl(DATA / "probe_questions_v2.jsonl")
    dev_ids = {r["qid"] for r in bench.read_jsonl(DATA / "dev_retrieval_v4.jsonl")}
    test_ids = {r["qid"] for r in bench.read_jsonl(DATA / "test_retrieval_v4.jsonl")}
    assert not dev_ids & test_ids
    positions = [i for i, p in enumerate(all_probes) if p["qid"] in dev_ids]
    probes = [all_probes[i] for i in positions]
    translations_path = DATA / "dev_translation_codex_v1.jsonl"
    translations = {r["qid"]: r for r in bench.read_jsonl(translations_path)}
    assert set(translations) == dev_ids == {p["qid"] for p in probes}
    for p in probes:
        assert hashlib.sha256(p["question_bn"].encode("utf-8")).hexdigest() == translations[p["qid"]]["source_question_sha256"]

    import torch
    import transformers
    import sentence_transformers
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(6)
    model = SentenceTransformer("BAAI/bge-m3", device="cpu", local_files_only=True)
    model.max_seq_length = 512
    originals = [p["question_bn"] for p in probes]
    english = [translations[p["qid"]]["question_en"] for p in probes]
    lengths = [len(model.tokenizer.encode(t, add_special_tokens=True, truncation=False)) for t in originals + english]
    vectors = model.encode(originals + english, batch_size=4, normalize_embeddings=True, show_progress_bar=True).astype(np.float32)
    revision = getattr(model[0].auto_model.config, "_commit_hash", None)
    assert vectors.shape == (2 * len(probes), 1024) and np.isfinite(vectors).all()
    del model
    gc.collect()
    original_vectors, translated_vectors = np.split(vectors, 2)
    cached = np.load(INDEX / "probe_query_v2.npy")[positions].astype(np.float32)
    cosines = (cached * original_vectors).sum(axis=1) / np.linalg.norm(cached, axis=1)
    print("Original query cache cosine: min", float(cosines.min()), "mean", float(cosines.mean()), flush=True)
    if np.min(cosines) < 0.99:
        raise RuntimeError("Current query encoder does not match the frozen BGE index closely enough.")

    corpus = bench.Corpus(DATA / "corpus_v1.jsonl")
    ids = json.loads((INDEX / "chunk_ids.json").read_text(encoding="utf-8"))
    embeddings = np.load(INDEX / "embeddings.npy").astype(np.float32)
    assert embeddings.shape == (len(ids), 1024)
    provision_ids = list(dict.fromkeys(corpus.prov[c] for c in ids))
    acts = list(dict.fromkeys(corpus.act[p] for p in provision_ids))
    act_numbers = {act: i for i, act in enumerate(acts)}
    provision_numbers = {p: i for i, p in enumerate(provision_ids)}
    chunk_provisions = np.array([provision_numbers[corpus.prov[c]] for c in ids])
    provision_acts = np.array([act_numbers[corpus.act[p]] for p in provision_ids])
    chunk_acts = provision_acts[chunk_provisions]
    # Average chunks within each provision, then provisions within each Act.
    provision_centroids = np.zeros((len(provision_ids), 1024), dtype=np.float32)
    np.add.at(provision_centroids, chunk_provisions, embeddings)
    provision_centroids /= np.bincount(chunk_provisions)[:, None]
    act_centroids = np.zeros((len(acts), 1024), dtype=np.float32)
    np.add.at(act_centroids, provision_acts, provision_centroids)
    act_centroids /= np.maximum(np.linalg.norm(act_centroids, axis=1, keepdims=True), 1e-12)
    del provision_centroids

    systems = {name: [] for name in ("cached_bge", "reencoded_bge", "translated_bge", "dual_query_rrf", "predicted_act_expansion", "oracle_gold_acts")}
    coverage = []
    for i, p in enumerate(probes):
        original_scores = embeddings @ original_vectors[i]
        translated_scores = embeddings @ translated_vectors[i]
        cached_scores = embeddings @ cached[i]
        ordered = np.argsort(-original_scores, kind="stable")
        direct = hybrid.provision_top([ids[j] for j in ordered], corpus.prov)
        translated = hybrid.provision_top([ids[j] for j in np.argsort(-translated_scores, kind="stable")], corpus.prov)
        cached_ranked = hybrid.provision_top([ids[j] for j in np.argsort(-cached_scores, kind="stable")], corpus.prov)
        dual = hybrid.fuse(direct, translated, corpus.prov)
        # Reserve half the 100 candidate slots for sections from predicted Acts.
        predicted_acts = np.argsort(-(act_centroids @ original_vectors[i]), kind="stable")[:10]
        expanded = direct[:50]
        seen = {corpus.prov[c] for c in expanded}
        for act in predicted_acts:
            added = 0
            for j in ordered[chunk_acts[ordered] == act]:
                cid = ids[j]
                provision = corpus.prov[cid]
                if provision in seen:
                    continue
                expanded.append(cid)
                seen.add(provision)
                added += 1
                if added == 5 or len(expanded) == 100:
                    break
            if len(expanded) == 100:
                break
        for j in ordered:
            if len(expanded) == 100:
                break
            cid = ids[j]
            if corpus.prov[cid] not in seen:
                expanded.append(cid)
                seen.add(corpus.prov[cid])
        assert len(expanded) == 100
        # Oracle diagnostic reveals what remains difficult if Act routing is perfect.
        gold = set(p["gold_provision_ids"])
        gold_acts = {act_numbers[corpus.act[g]] for g in gold}
        oracle_chunks = [ids[j] for j in ordered[np.isin(chunk_acts[ordered], list(gold_acts))]]
        oracle = hybrid.provision_top(oracle_chunks, corpus.prov)
        for name, ranking in (("cached_bge", cached_ranked), ("reencoded_bge", direct), ("translated_bge", translated),
                              ("dual_query_rrf", dual[:100]), ("predicted_act_expansion", expanded), ("oracle_gold_acts", oracle)):
            systems[name].append(ranking)
        coverage.append({"qid": p["qid"], "language": p["lang_tag"],
                         "dual_union_hit": bool(gold & {corpus.prov[c] for c in dual}),
                         "predicted_act_hit10": bool(gold_acts & set(predicted_acts.tolist()))})

    metrics = ("R@1", "R@10", "R@50", "R@100", "Recall@10", "nDCG@10", "ActR@10")
    per_query = {name: bench.score_queries(ranking, probes, corpus) for name, ranking in systems.items()}
    aggregates = {}
    for name, rows in per_query.items():
        aggregates[name] = {}
        for tag in ("all", "english", "bengali", "mixed"):
            sub = [r for r in rows if tag == "all" or r["lang_tag"] == tag]
            if sub:
                vectors = [bench.query_vector(r, name) for r in sub]
                aggregates[name][tag] = {"n": len(sub), **{m: float(np.mean([v[m] for v in vectors])) for m in metrics}}
    report = {"built_by": "scripts/86_development_retrieval_diagnostic.py", "population": "dev36 only",
              "notes": "Exploratory legacy labels. English translations generated from question text only by Codex, without expert review. Original and translated BGE queries re-encoded with matching local checkpoint. Oracle uses gold Acts and is not an end-to-end system. R@k denotes Hit@k.",
              "query_encoder": {"model": "BAAI/bge-m3", "revision": revision, "dtype": "float32", "max_seq_length": 512,
                                "torch": torch.__version__, "transformers": transformers.__version__, "sentence_transformers": sentence_transformers.__version__,
                                "original_cache_cosine_min": float(cosines.min()), "original_cache_cosine_mean": float(cosines.mean()),
                                "original_max_tokens": max(lengths[:len(probes)]), "translation_max_tokens": max(lengths[len(probes):]),
                                "truncated_original_count": sum(n > 512 for n in lengths[:len(probes)]),
                                "truncated_translation_count": sum(n > 512 for n in lengths[len(probes):])},
              "hashes": {str(p): hybrid.sha(p) for p in (DATA / "corpus_v1.jsonl", DATA / "probe_questions_v2.jsonl", translations_path,
                                                         INDEX / "embeddings.npy", INDEX / "probe_query_v2.npy", INDEX / "chunk_ids.json")},
              "aggregates": aggregates, "coverage": coverage, "per_query": per_query,
              "manual_question_flags": {"prot_0008_06": "Refers to an unspecified situation.", "prot_0100_07": "Numbered follow-up refers to property without the preceding context.", "prot_0114_03": "Contains child-maintenance advice followed by an unrelated kidney-sale question."}}
    out = Path("results/runs/development_retrieval_diagnostic_v1.json")
    with out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    print(json.dumps(aggregates, indent=1), flush=True)
    print("Saved", out, flush=True)


if __name__ == "__main__":
    main()
