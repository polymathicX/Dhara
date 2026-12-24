"""Exploratory oracle ladder: which kind of missing information costs a citizen question its statute?

    python scripts/96_oracle_cue_ladder.py            # ~4 min on CPU; reads the cached index

The question text is never edited. One short cue, taken from the gold label, is
appended to it, from vague to specific:

    + domain   the area of law in Bangla ("পারিবারিক আইন ও উত্তরাধিকার")
    + heading  the marginal heading of the designated section
    + act      the title of the designated Act
    + foil     the title of a different Act that some other sampled question needs

These are ORACLE conditions. They measure headroom and must never be reported as
a system. The foil separates "this information helps" from "any extra legal words
help". Only questions with exactly one designated provision are used, so each cue
is unambiguous, and only one question per source case, so items are independent.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.stdout.reconfigure(encoding="utf-8")


def import_script(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=120, help="maximum number of questions")
    parser.add_argument("--out", type=Path, default=Path("results/runs/oracle_cue_ladder_v1.json"))
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"Frozen output exists: {args.out}. Choose a new --out.")
    started = time.time()
    pilot = import_script("pilot", "94_question_shape_pilot.py")
    bench = import_script("benchmark", "78_unified_benchmark.py")
    hybrid = import_script("hybrid", "83_hybrid_rerank.py")

    info = {}
    for row in bench.read_jsonl(bench.CORPUS):
        info.setdefault(row["provision_id"], row)
    domains = {d["id"]: d["name_bn"] for d in yaml.safe_load(Path("configs/domains.yaml").read_text(encoding="utf-8"))["domains"]}
    gold_domain = {r["qid"]: r["domain"] for r in bench.read_jsonl(Path("data/processed/gold_verified_v3.jsonl"))}

    probes = bench.read_jsonl(bench.PROBES)
    pool = [i for i, p in enumerate(probes) if len(p["gold_provision_ids"]) == 1 and gold_domain[p["qid"]] in domains
            and info[p["gold_provision_ids"][0]]["provision_title_bn"]]
    rng = random.Random(20261225)
    rng.shuffle(pool)
    chosen, cases = [], set()
    for i in pool:
        case = probes[i]["qid"].rsplit("_", 1)[0]
        if case not in cases and len(chosen) < args.n:
            cases.add(case)
            chosen.append(i)
    chosen.sort()
    subset = [probes[i] for i in chosen]
    gold = [info[p["gold_provision_ids"][0]] for p in subset]
    acts = sorted({(g["act_id"], g["act_title_bn"]) for g in gold})
    cues = {
        "domain": [domains[gold_domain[p["qid"]]] for p in subset],
        "heading": [g["provision_title_bn"] for g in gold],
        "act": [g["act_title_bn"] for g in gold],
        "foil": [rng.choice([t for a, t in acts if a != g["act_id"]]) for g in gold],
    }

    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(10)
    model = SentenceTransformer("BAAI/bge-m3", device="cpu", revision=pilot.REVISION, local_files_only=True)
    model.max_seq_length = 512
    texts = [f"{p['question_bn']} {cue}" for name in cues for p, cue in zip(subset, cues[name])]
    encoded = model.encode(texts, batch_size=16, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    del model

    corpus = bench.Corpus(bench.CORPUS)
    docs = np.load(pilot.INDEX / "embeddings.npy").astype(np.float32)
    chunk_ids = json.loads((pilot.INDEX / "chunk_ids.json").read_text(encoding="utf-8"))
    queries = {"original": np.load(pilot.INDEX / "probe_query_v2.npy").astype(np.float32)[chosen]}
    for k, name in enumerate(cues):
        queries[name] = encoded[k * len(subset):(k + 1) * len(subset)]

    per_query, vectors = {}, {}
    for name, q in queries.items():
        rankings = []
        for score in q @ docs.T:
            top = np.argpartition(score, -pilot.DEPTH)[-pilot.DEPTH:]
            top = top[np.argsort(-score[top], kind="stable")]
            rankings.append(hybrid.provision_top([chunk_ids[j] for j in top], corpus.prov))
        per_query[name] = bench.score_queries(rankings, subset, corpus)
        vectors[name] = [bench.query_vector(r, name) for r in per_query[name]]

    metrics = ("R@10", "R@100", "nDCG@10", "ActR@10")
    clusters = [p["qid"] for p in subset]
    slices = {"all": range(len(subset)),
              "english_target": [i for i, g in enumerate(gold) if g["language"] == "english"],
              "bangla_target": [i for i, g in enumerate(gold) if g["language"] == "bengali"]}
    aggregates = {s: {"n": len(idx), **{n: {m: round(float(np.mean([v[i][m] for i in idx])), 4) for m in metrics}
                                        for n, v in vectors.items()}} for s, idx in slices.items()}
    pairs = [(n, "original") for n in cues] + [("act", "foil"), ("heading", "foil"), ("domain", "foil")]
    contrasts = {f"{a} - {b}": {m: pilot.cluster_bootstrap(np.array([x[m] - y[m] for x, y in zip(vectors[a], vectors[b])]), clusters)
                                for m in metrics} for a, b in pairs}
    report = {"run_id": args.out.stem, "built_by": "scripts/96_oracle_cue_ladder.py", "status": "exploratory_oracle_not_a_system",
              "config": {"model": "BAAI/bge-m3", "revision": pilot.REVISION, "sample_seed": 20261225, "n": len(subset),
                         "sampling": "single designated provision, one question per source case", "bootstrap": pilot.B},
              "input_sha256": {"corpus": hybrid.sha(bench.CORPUS), "probes": hybrid.sha(bench.PROBES),
                               "index": hybrid.sha(pilot.INDEX / "embeddings.npy")},
              "notes": "Cues come from the gold label. English-only Acts give English headings and titles, so for those "
                       "targets heading/act also add a language cue. Headings are part of the indexed document text. "
                       "Legacy citizen labels, not legally re-reviewed.",
              "aggregates": aggregates, "contrasts": contrasts, "per_query": per_query}
    with args.out.open("x", encoding="utf-8", newline="\n") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=1)
    print(json.dumps({"aggregates": aggregates, "contrasts": contrasts}, indent=None))
    print(f"{time.time() - started:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
