"""Exploratory pilot: is the citizen/control gap about question *shape*?

    python scripts/94_question_shape_pilot.py

Checks the assumptions behind the BLP cue study before anyone drafts variants:

1. Shape. How long are citizen questions and published control stems, and how
   often does each already name an Act or a section?
2. V1 sanity. Does re-laying the same words on separate lines change what BGE-M3
   sees at all, or does its tokenizer erase the change?
3. Narrative versus ask. On the citizen questions, compare the cached full-question
   ranking with (a) only the sentences ending in "?", (b) everything else, and
   (c) max-similarity over the full question and each of its sentences.
4. Power. What effect on nDCG@10 can 44/60/88 paired items detect?

Everything here is deterministic and question-only: no gold label, Act name or
rewrite enters a query. It is still exploratory. The 480 questions have been
scored many times before, and dropping sentences can drop legal facts, so (a) and
(b) are probes of where the signal sits, not meaning-preserving variants. Only
aggregate counts are reported for the reserved future-evaluation control stems.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

INDEX = Path("models/index_bge_m3_acttitle_v1")
CONTROL = Path("data/external/mahadi_nllp2026/handbuilt-control-150-short.json")
MAPPING = Path("data/processed/mahadi_control_provision_map_v1.jsonl")
CONTROL_RUN = Path("results/runs/mahadi_control_baseline_v1.json")
REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
DEPTH = 400  # chunks; comfortably more than 100 unique provisions
B = 10_000

SENTENCE = re.compile(r"(?<=[।?!.])\s+")
SECTION = re.compile(r"(ধারা|অনুচ্ছেদ)\s*[-–:]?\s*[০-৯0-9]|[০-৯0-9]+\s*(নং|নম্বর)?\s*(ধারা|অনুচ্ছেদ)"
                     r"|\b(sections?|articles?)\s+\d", re.I)
ACT = re.compile(r"দণ্ডবিধি|কার্যবিধি|সংবিধান|অধ্যাদেশ|সাক্ষ্য আইন|তামাদি আইন|প্রতিকার আইন|সুরক্ষা আইন"
                 r"|সংরক্ষণ আইন|শ্রম আইন|দমন আইন|নিরোধ আইন|হস্তান্তর আইন|নিবন্ধন আইন|রেজিস্ট্রেশন আইন"
                 r"|\b(Penal Code|Code of (Civil|Criminal) Procedure|Constitution|Ordinance|\w+ Act)\b")


def import_script(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sentences(text: str) -> list[str]:
    return [s for s in SENTENCE.split(text.strip()) if s]


def shape(texts: list[str]) -> dict:
    words = [len(t.split()) for t in texts]
    sents = [len(sentences(t)) for t in texts]
    return {"n": len(texts), "median_words": statistics.median(words), "median_sentences": statistics.median(sents),
            "single_sentence": sum(s == 1 for s in sents), "names_an_act": sum(bool(ACT.search(t)) for t in texts),
            "names_a_section": sum(bool(SECTION.search(t)) for t in texts)}


def cluster_bootstrap(diff: np.ndarray, clusters: list[str], seed: int = 0) -> dict:
    """95% CI on the mean paired difference, resampling source cases, not questions."""
    names = sorted(set(clusters))
    where = {c: i for i, c in enumerate(names)}
    idx = np.array([where[c] for c in clusters])
    total, count = np.bincount(idx, diff), np.bincount(idx)
    draws = np.random.default_rng(seed).integers(0, len(names), (B, len(names)))
    means = total[draws].sum(1) / count[draws].sum(1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {"delta": round(float(diff.mean()), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "wins": int((diff > 0).sum()), "losses": int((diff < 0).sum()), "n": len(diff), "clusters": len(names)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("results/runs/question_shape_pilot_v1.json"))
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"Frozen output exists: {args.out}. Choose a new --out.")
    started = time.time()
    bench = import_script("benchmark", "78_unified_benchmark.py")
    hybrid = import_script("hybrid", "83_hybrid_rerank.py")

    probes = bench.read_jsonl(bench.PROBES)
    mapped = {r["item_id"]: r for r in bench.read_jsonl(MAPPING) if r["mapping_status"] == "mapped"}
    control = [r for r in json.loads(CONTROL.read_text(encoding="utf-8")) if r["item_id"] in mapped]
    assert len(control) == 132 and len(probes) == 480

    # 1. shape, and the existing control baseline split by whether the stem names an Act
    shapes = {"citizen": shape([p["question_bn"] for p in probes])}
    baseline = {r["qid"]: r for r in json.loads(CONTROL_RUN.read_text(encoding="utf-8"))["per_query"]["direct_bge"]}
    control_by_cue = {}
    for lang in ("Bangla", "English"):
        items = [r for r in control if r["language"] == lang]
        shapes[f"control_{lang.lower()}"] = shape([r["question_stem"] for r in items])
        for label, want in (("names_act_or_section", True), ("no_identifier", False)):
            rows = [baseline[r["item_id"]] for r in items
                    if bool(ACT.search(r["question_stem"]) or SECTION.search(r["question_stem"])) is want]
            control_by_cue[f"{lang.lower()}|{label}"] = {
                "n": len(rows), "Hit@10": round(float(np.mean([bool(r["rank_sec"] and r["rank_sec"] <= 10) for r in rows])), 4)
                if rows else None}

    # 3a. question-only views of each citizen question
    eligible = []
    for i, p in enumerate(probes):
        parts = sentences(p["question_bn"])
        ask = [s for s in parts if s.rstrip("”\"' ").endswith("?")]
        facts = [s for s in parts if s not in ask]
        if ask and facts:
            eligible.append((i, " ".join(ask), " ".join(facts), parts))

    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(8)
    model = SentenceTransformer("BAAI/bge-m3", device="cpu", revision=REVISION, local_files_only=True)
    model.max_seq_length = 512

    # 2. does a line break survive tokenization?
    multi = [p["question_bn"] for p in probes if len(sentences(p["question_bn"])) > 1]
    tok = model.tokenizer
    same_as_spaces = sum(tok("\n".join(sentences(t)))["input_ids"] == tok(" ".join(sentences(t)))["input_ids"] for t in multi)

    unique = sorted({t for _, a, f, parts in eligible for t in (a, f, *parts)}, key=len)
    check = [probes[i]["question_bn"] for i, *_ in eligible[:12]]
    encoded = model.encode(unique + check, batch_size=32, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    row_of = {t: j for j, t in enumerate(unique)}
    print(f"encoded {len(unique)} texts at {time.time() - started:.0f}s", flush=True)
    del model

    corpus = bench.Corpus(bench.CORPUS)
    docs = np.load(INDEX / "embeddings.npy").astype(np.float32)
    chunk_ids = json.loads((INDEX / "chunk_ids.json").read_text(encoding="utf-8"))
    cached = np.load(INDEX / "probe_query_v2.npy").astype(np.float32)
    fidelity = float((encoded[len(unique):] * cached[[i for i, *_ in eligible[:12]]]).sum(1).min())
    assert fidelity > 0.999, f"cached query vectors do not match this encoder: {fidelity}"

    sims = encoded[:len(unique)] @ docs.T
    full = cached[[i for i, *_ in eligible]] @ docs.T

    def rank(score: np.ndarray) -> list[str]:
        top = np.argpartition(score, -DEPTH)[-DEPTH:]
        return hybrid.provision_top([chunk_ids[j] for j in top[np.argsort(-score[top], kind="stable")]], corpus.prov)

    systems = {
        "full": [rank(s) for s in full],
        "ask_only": [rank(sims[row_of[a]]) for _, a, _, _ in eligible],
        "facts_only": [rank(sims[row_of[f]]) for _, _, f, _ in eligible],
        "max_full_and_sentences": [rank(np.maximum(full[n], sims[[row_of[s] for s in parts]].max(0)))
                                   for n, (_, _, _, parts) in enumerate(eligible)],
    }
    subset = [probes[i] for i, *_ in eligible]
    per_query = {name: bench.score_queries(r, subset, corpus) for name, r in systems.items()}
    vectors = {name: [bench.query_vector(r, name) for r in rows] for name, rows in per_query.items()}
    metrics = ("R@10", "R@100", "nDCG@10", "ActR@10")
    clusters = [p["qid"].rsplit("_", 1)[0] for p in subset]

    aggregates = {n: {m: round(float(np.mean([v[m] for v in vs])), 4) for m in metrics} for n, vs in vectors.items()}
    contrasts = {f"{n} - full": {m: cluster_bootstrap(np.array([a[m] - b[m] for a, b in zip(vs, vectors["full"])]), clusters)
                                 for m in metrics} for n, vs in vectors.items() if n != "full"}

    # descriptive: full-question recall by length, inside one cohort
    order = np.argsort([len(p["question_bn"].split()) for p in probes], kind="stable")
    everyone = {r["qid"]: r for r in json.loads(Path("results/runs/unified_benchmark_v1.json").read_text(encoding="utf-8"))["per_query"]["acttitle"]}
    by_length = []
    for third in np.array_split(order, 3):
        rows = [everyone[probes[i]["qid"]] for i in third]
        words = [len(probes[i]["question_bn"].split()) for i in third]
        by_length.append({"n": len(rows), "words": [min(words), max(words)],
                          "Hit@10": round(float(np.mean([bool(r["rank_sec"] and r["rank_sec"] <= 10) for r in rows])), 4)})

    # 4. smallest detectable nDCG@10 difference, 80% power, two-sided
    pairs = json.loads(Path("results/runs/register_pair_probe_v1.json").read_text(encoding="utf-8"))["per_query"]
    gain = lambda r: 1 / math.log2(r + 1) if r and r <= 10 else 0.0  # noqa: E731
    sd = {"ask_only_vs_full": float(np.std([a["nDCG@10"] - b["nDCG@10"] for a, b in zip(vectors["ask_only"], vectors["full"])], ddof=1)),
          "register_pairs_first_hit": float(np.std([gain(p["bge_m3_acttitle|formal"]) - gain(p["bge_m3_acttitle|colloquial"]) for p in pairs], ddof=1))}
    power = {name: {"paired_sd": round(s, 4), **{f"mde_n{n}": round((1.960 + 0.842) * s / math.sqrt(n), 4) for n in (44, 60, 88)},
                    **{f"mde_n{n}_two_tests": round((2.241 + 0.842) * s / math.sqrt(n), 4) for n in (44, 60, 88)}} for name, s in sd.items()}

    report = {
        "run_id": args.out.stem, "built_by": "scripts/94_question_shape_pilot.py", "status": "exploratory",
        "input_sha256": {"corpus": hybrid.sha(bench.CORPUS), "probes": hybrid.sha(bench.PROBES), "control": hybrid.sha(CONTROL),
                         "index": hybrid.sha(INDEX / "embeddings.npy"), "cached_queries": hybrid.sha(INDEX / "probe_query_v2.npy")},
        "config": {"model": "BAAI/bge-m3", "revision": REVISION, "max_seq_length": 512, "bootstrap": B, "seed": 0,
                   "cluster": "source case (qid without its last field)", "min_cosine_reencoded_vs_cached": round(fidelity, 5)},
        "notes": "Legacy citizen questions, previously scored many times. ask_only and facts_only remove content, so they "
                 "locate signal and are not equivalent variants. R@k is any-hit (Hit@k). Act/section detection is by regex. "
                 "Holm/Bonferroni with two primary tests corresponds to the *_two_tests columns.",
        "question_shape": shapes, "control_hit10_by_identifier": control_by_cue,
        "newline_tokenization": {"multi_sentence_questions": len(multi), "identical_token_ids_to_spaces": same_as_spaces},
        "citizen_hit10_by_length_third": by_length, "n_eligible": len(eligible),
        "aggregates": aggregates, "contrasts": contrasts, "power_ndcg10": power, "per_query": per_query,
    }
    with args.out.open("x", encoding="utf-8", newline="\n") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in report.items() if k not in ("per_query", "input_sha256")}, ensure_ascii=False, indent=1))
    print(f"{time.time() - started:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
