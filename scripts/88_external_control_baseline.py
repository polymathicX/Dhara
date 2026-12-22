"""Zero-shot citation-recovery feasibility check on the published supplied-law control."""
from __future__ import annotations

import gc
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

SOURCE = Path("data/external/mahadi_nllp2026/handbuilt-control-150-short.json")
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
    source = {r["item_id"]: r for r in json.loads(SOURCE.read_text(encoding="utf-8"))}
    mapping = [r for r in bench.read_jsonl(DATA / "mahadi_control_provision_map_v1.jsonl") if r["mapping_status"] == "mapped"]
    mapping_report = json.loads(Path("results/runs/mahadi_control_mapping_v1.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == mapping_report["source_sha256"]
    assert len(mapping) == 132 and len({r["item_id"] for r in mapping}) == len(mapping)
    probes = [{"qid": r["item_id"], "question_bn": source[r["item_id"]]["question_stem"],
               "gold_provision_ids": r["provision_ids"], "lang_tag": r["language"].casefold()} for r in mapping]

    import torch
    import sentence_transformers
    import transformers
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(6)
    model = SentenceTransformer("BAAI/bge-m3", device="cpu", revision="5617a9f61b028005a4858fdac845db406aefb181", local_files_only=True)
    model.max_seq_length = 512
    texts = [p["question_bn"] for p in probes]
    lengths = [len(model.tokenizer.encode(t, truncation=False)) for t in texts]
    vectors = model.encode(texts, batch_size=8, normalize_embeddings=True, show_progress_bar=True).astype(np.float32)
    assert vectors.shape == (len(probes), 1024) and np.isfinite(vectors).all()
    del model
    gc.collect()

    corpus = bench.Corpus(DATA / "corpus_v1.jsonl")
    ids = json.loads((INDEX / "chunk_ids.json").read_text(encoding="utf-8"))
    embeddings = np.load(INDEX / "embeddings.npy").astype(np.float32)
    assert embeddings.shape == (len(ids), 1024)
    direct, oracle = [], []
    for p, vector in zip(probes, vectors):
        order = np.argsort(-(embeddings @ vector), kind="stable")
        chunks = [ids[j] for j in order]
        direct.append(hybrid.provision_top(chunks, corpus.prov))
        gold_acts = {corpus.act[g] for g in p["gold_provision_ids"]}
        oracle.append(hybrid.provision_top([c for c in chunks if corpus.act[corpus.prov[c]] in gold_acts], corpus.prov))
    rankings = {"direct_bge": direct, "oracle_gold_act": oracle}
    per_query = {name: bench.score_queries(r, probes, corpus) for name, r in rankings.items()}
    cue_items = {r["item_id"] for r in mapping if r["target_section_mentioned_in_stem"]}
    metrics = ("R@1", "R@10", "R@50", "R@100", "nDCG@10", "ActR@1", "ActR@10")
    aggregates = {}
    for name, rows in per_query.items():
        aggregates[name] = {}
        for label, subset in (("all", rows), ("bangla_query", [r for r in rows if r["lang_tag"] == "bangla"]),
                              ("english_query", [r for r in rows if r["lang_tag"] == "english"]),
                              ("no_detected_target_section_in_stem", [r for r in rows if r["qid"] not in cue_items])):
            v = [bench.query_vector(r, name) for r in subset]
            aggregates[name][label] = {"n": len(v), **{m: float(np.mean([r[m] for r in v])) for m in metrics}}

    report = {"built_by": "scripts/88_external_control_baseline.py", "input_sha256": {"source": mapping_report["source_sha256"],
               "corpus": hybrid.sha(DATA / "corpus_v1.jsonl"), "map": hybrid.sha(DATA / "mahadi_control_provision_map_v1.jsonl"),
               "index": hybrid.sha(INDEX / "embeddings.npy"), "chunk_ids": hybrid.sha(INDEX / "chunk_ids.json")},
              "config": {"model": "BAAI/bge-m3", "revision": "5617a9f61b028005a4858fdac845db406aefb181", "max_seq_length": 512,
                         "dtype": "float32", "torch": torch.__version__, "transformers": transformers.__version__,
                         "sentence_transformers": sentence_transformers.__version__, "max_query_tokens": max(lengths),
                         "truncated_query_count": sum(n > 512 for n in lengths)},
              "notes": "Exploratory fixed zero-shot benchmark using only source question stems, without options or gold context as input. Single published reference per item. Oracle knows the published governing Act. Source language groups are separate questions, not parallel translations. This is citation recovery, not legal answer correctness or a representative citizen eval. Statutory-version equivalence and near-duplicate exposure remain unchecked.",
              "aggregates": aggregates, "per_query": per_query}
    path = Path("results/runs/mahadi_control_baseline_v1.json")
    with path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    print(json.dumps(aggregates, indent=2), flush=True)
    print("Saved", path, flush=True)


if __name__ == "__main__":
    main()
