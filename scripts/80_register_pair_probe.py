"""Controlled register-gap probe: the same question, colloquial vs formal, same retriever.

    python scripts/80_register_pair_probe.py

Roadmap item 3.3 (docs/research/archive/ROADMAP.md). The LSTM perplexity result
cannot carry the register-gap claim (its median points the other way), and the
lexical-overlap statistic is descriptive. This holds the retriever fixed and
changes only the register of the query: data/processed/synth_register_pairs_v1.jsonl
has 70 answerable gold questions, each with a formal-legal-Bangla rewrite
(`question_formal_bn`) of the same content. If register is a real barrier, the
formal rewrite should retrieve the gold provision more often, and the effect
should be largest for the lexical retriever.

Caveats the paper must carry, and that the output records:
- the formal rewrites are LLM-written (`pair_source = llm_synthetic`), so a rewrite
  may inject legal vocabulary beyond register, e.g. an Act name. The script counts
  rewrites that mention an Act/section marker so this can be checked;
- n = 70 is a pilot; the bootstrap CI says how far it can be trusted.

Systems: tuned BM25 (k1=0.9, b=0.4), zero-shot BGE-m3 on the section template and
on the Act-title template (queries encoded here with the base model, as the
indices were).
"""

from __future__ import annotations

import json
import pathlib
import re
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from dhara import schema  # noqa: E402
from dhara.metrics import first_hit  # noqa: E402
from dhara.normalize import content_tokens  # noqa: E402
from dhara.retrievers.bm25 import BM25Retriever  # noqa: E402

P = pathlib.Path("data/processed")
CORPUS = P / "corpus_v1.jsonl"
DEPTH = 200
B = 10_000


def read_jsonl(path: pathlib.Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def boot(d: np.ndarray, rng) -> tuple[float, float]:
    idx = rng.integers(0, len(d), size=(B, len(d)))
    lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path("results/runs/register_pair_probe_v1.json"))
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"Frozen output exists: {args.out}. Choose a new --out path.")
    pairs = read_jsonl(P / "synth_register_pairs_v1.jsonl")
    gold = {g["qid"]: g for g in read_jsonl(P / "gold_verified_v3.jsonl")}
    pairs = [p for p in pairs if p["qid"] in gold and gold[p["qid"]]["answerable"]]
    golds = [set(gold[p["qid"]]["relevant_provision_ids"]) for p in pairs]
    chunks = list(schema.read_jsonl(CORPUS))
    prov = {c.chunk_id: c.provision_id for c in chunks}
    text_of = {}
    for c in chunks:
        text_of.setdefault(c.provision_id, []).append(c.text_bn)

    marker = re.compile(r"ধারা|আইন|অধ্যাদেশ|Act|Ordinance|Code")
    leak = [p["qid"] for p in pairs if marker.search(p["question_formal_bn"]) and not marker.search(p["question_bn"])]

    def overlap(q: str, g: set) -> float:
        qt = set(content_tokens(q))
        gt = set(t for pid in g for txt in text_of.get(pid, []) for t in content_tokens(txt))
        return len(qt & gt) / len(qt) if qt else 0.0

    ov = {
        "colloquial_median": float(np.median([overlap(p["question_bn"], g) for p, g in zip(pairs, golds)])),
        "formal_median": float(np.median([overlap(p["question_formal_bn"], g) for p, g in zip(pairs, golds)])),
    }

    ranks = {}
    bm = BM25Retriever(k1=0.9, b=0.4)
    bm.index(chunks)
    for reg, field in (("colloquial", "question_bn"), ("formal", "question_formal_bn")):
        ranks[("bm25", reg)] = [first_hit((prov[c] for c, _ in bm.search(p[field], k=DEPTH)), g)
                                for p, g in zip(pairs, golds)]
    del bm

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("BAAI/bge-m3", device="cpu")
    model.max_seq_length = 512
    qv = {reg: model.encode([p[f] for p in pairs], batch_size=8, normalize_embeddings=True).astype(np.float32)
          for reg, f in (("colloquial", "question_bn"), ("formal", "question_formal_bn"))}
    del model
    for name, idx in (("bge_m3_zeroshot", "models/index_bge_m3_zeroshot_v1"),
                      ("bge_m3_acttitle", "models/index_bge_m3_acttitle_v1")):
        emb = np.load(pathlib.Path(idx) / "embeddings.npy").astype(np.float32)
        ids = json.loads((pathlib.Path(idx) / "chunk_ids.json").read_text(encoding="utf-8"))
        for reg in ("colloquial", "formal"):
            s = qv[reg] @ emb.T
            out = []
            for row, g in zip(s, golds):
                top = np.argpartition(row, -DEPTH)[-DEPTH:]
                top = top[np.argsort(row[top])[::-1]]
                out.append(first_hit((prov[ids[j]] for j in top), g))
            ranks[(name, reg)] = out
        del emb

    rng = np.random.default_rng(0)
    results = []
    for name in ("bm25", "bge_m3_zeroshot", "bge_m3_acttitle"):
        for k in (1, 10, 100):
            c = np.array([r is not None and r <= k for r in ranks[(name, "colloquial")]], float)
            f = np.array([r is not None and r <= k for r in ranks[(name, "formal")]], float)
            lo, hi = boot(f - c, rng)
            results.append({"system": name, "k": k, "n": len(c), "colloquial": round(c.mean(), 4),
                            "formal": round(f.mean(), 4), "delta_formal_minus_colloquial": round((f - c).mean(), 4),
                            "ci_lo": lo, "ci_hi": hi, "significant": bool(lo > 0 or hi < 0)})
    run = {
        "run_id": args.out.stem,
        "built_by": "scripts/80_register_pair_probe.py",
        "n_pairs": len(pairs),
        "formal_rewrites_adding_act_or_section_marker": leak,
        "content_token_overlap_with_gold_provision": ov,
        "results": results,
        "per_query": [{"qid": p["qid"], **{f"{n}|{r}": ranks[(n, r)][i] for (n, r) in ranks}}
                      for i, p in enumerate(pairs)],
    }
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(run, stream, ensure_ascii=False, indent=1)
    print("pairs:", len(pairs), "| formal rewrites adding an Act/section marker:", len(leak))
    print("overlap with gold (median):", ov)
    for r in results:
        print(f"  {r['system']:16s} R@{r['k']:<3d} colloquial={r['colloquial']:.3f} formal={r['formal']:.3f} "
              f"delta={r['delta_formal_minus_colloquial']:+.3f} [{r['ci_lo']:+.3f},{r['ci_hi']:+.3f}]"
              f"{' SIG' if r['significant'] else ''}")


if __name__ == "__main__":
    main()
