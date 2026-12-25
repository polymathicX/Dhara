"""Build a dense index for any sentence-transformers checkpoint, resumably, on CPU.

    python scripts/77_build_dense_index_cpu.py --model BAAI/bge-m3 --template v6 \
        --max-seq 384 --out models/index_bge_m3_zeroshot_v6tpl

    python scripts/77_build_dense_index_cpu.py --model intfloat/multilingual-e5-base \
        --template zeroshot --max-seq 512 --query-prefix "query: " \
        --passage-prefix "passage: " --out models/index_me5_base_zeroshot

Written for the paper baselines (roadmap Phase 2.2) and for a template-matched
zero-shot control for the v6 fine-tune, on a machine with no GPU. A 39,484-chunk
corpus through a 568M-parameter encoder takes hours on CPU, so the corpus is
encoded in shards written to `<out>/shards/` and a restarted run skips finished
shards instead of starting over.

Besides the corpus it encodes the query sets the unified benchmark scores:
`probe_query_v2.npy` (the 480 answerable adjudicated questions, row order of
probe_questions_v2.jsonl) and `unanswerable_query.npy` (the 72 unanswerable rows
of gold_verified_v3.jsonl, for abstention curves). The output layout is the one
scripts/13_eval_dense_index.py and scripts/78_unified_benchmark.py read.

Templates are the three already used in this repo, copied verbatim:
- zeroshot: provision_title_bn + " " + text_bn  (models/index_bge_m3_zeroshot_v1)
- acttitle: act_title_bn + act_title_en + provision_title_bn + text_bn  (acttitle_v1)
- v6:       "Act: {act} | Section: {no} | {text_raw}"  (scripts/76, the v6 fine-tune)
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np

WORKDIR = pathlib.Path(__file__).resolve().parents[1]
CORPUS = WORKDIR / "data" / "processed" / "corpus_v1.jsonl"
PROBES_V2 = WORKDIR / "data" / "processed" / "probe_questions_v2.jsonl"
GOLD_V3 = WORKDIR / "data" / "processed" / "gold_verified_v3.jsonl"
SHARD = 2048


def read_jsonl(path: pathlib.Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def doc_zeroshot(r: dict) -> str:
    return f"{r.get('provision_title_bn') or ''} {r.get('text_bn') or ''}".strip()


def doc_acttitle(r: dict) -> str:
    parts = [r.get("act_title_bn"), r.get("act_title_en"), r.get("provision_title_bn"), r.get("text_bn")]
    return " ".join(p for p in parts if p).strip()


def doc_v6(r: dict) -> str:
    title = r.get("act_title_bn") or r.get("act_title_en") or ""
    section = r.get("provision_no_ascii") or r.get("provision_no_bn") or ""
    return f"Act: {title} | Section: {section} | {r.get('text_raw') or r.get('text_bn') or ''}"


TEMPLATES = {"zeroshot": doc_zeroshot, "acttitle": doc_acttitle, "v6": doc_v6}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--template", choices=sorted(TEMPLATES), required=True)
    ap.add_argument("--max-seq", type=int, default=512)
    ap.add_argument("--query-prefix", default="")
    ap.add_argument("--passage-prefix", default="")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--device", default="cpu", help="cuda builds a 39,484-chunk index in minutes instead of hours")
    ap.add_argument("--trust-remote-code", action="store_true")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--queries-only", action="store_true",
                    help="encode only the query sets (the corpus index already exists)")
    args = ap.parse_args()

    import torch
    from sentence_transformers import SentenceTransformer

    if args.threads:
        torch.set_num_threads(args.threads)
    model = SentenceTransformer(args.model, device=args.device, trust_remote_code=args.trust_remote_code)
    model.max_seq_length = args.max_seq
    out = args.out
    (out / "shards").mkdir(parents=True, exist_ok=True)

    def enc(texts: list[str]) -> np.ndarray:
        return model.encode(texts, batch_size=args.batch_size, normalize_embeddings=True,
                            convert_to_numpy=True, show_progress_bar=False).astype(np.float32)

    # Queries first: they are cheap, and the benchmark can start on them.
    probes = read_jsonl(PROBES_V2)
    unans = [g for g in read_jsonl(GOLD_V3) if not g["answerable"]]
    np.save(out / "probe_query_v2.npy", enc([args.query_prefix + p["question_bn"] for p in probes]))
    np.save(out / "unanswerable_query.npy", enc([args.query_prefix + g["question_bn"] for g in unans]))
    (out / "unanswerable_qids.json").write_text(json.dumps([g["qid"] for g in unans]), encoding="utf-8")
    print(f"queries encoded: {len(probes)} answerable, {len(unans)} unanswerable", flush=True)

    if not args.queries_only:
        corpus = read_jsonl(CORPUS)
        docs = [args.passage_prefix + TEMPLATES[args.template](r) for r in corpus]
        n_shards = (len(docs) + SHARD - 1) // SHARD
        t0 = time.time()
        for s in range(n_shards):
            path = out / "shards" / f"{s:03d}.npy"
            if path.exists():
                continue
            np.save(path, enc(docs[s * SHARD:(s + 1) * SHARD]))
            print(f"shard {s + 1}/{n_shards} done, {time.time() - t0:.0f}s elapsed", flush=True)
        emb = np.concatenate([np.load(out / "shards" / f"{s:03d}.npy") for s in range(n_shards)])
        assert emb.shape[0] == len(corpus)
        np.save(out / "embeddings.npy", emb)
        (out / "chunk_ids.json").write_text(json.dumps([r["chunk_id"] for r in corpus]), encoding="utf-8")

    manifest = {
        "checkpoint": args.model,
        "max_seq_length": args.max_seq,
        "query_prefix": args.query_prefix,
        "passage_prefix": args.passage_prefix,
        "template": args.template,
        "dim": int(model.get_sentence_embedding_dimension()),
        "dtype": "float32",
        "normalized": True,
        "corpus_file": "data/processed/corpus_v1.jsonl",
        "fine_tuned": "finetuned" in args.model,
        "built_by": "scripts/77_build_dense_index_cpu.py",
        "built_on": args.device.upper(),
        "built_date": time.strftime("%Y-%m-%d"),
        "probe_query_file": "probe_query_v2.npy",
        "probe_query_source": "data/processed/probe_questions_v2.jsonl (480 rows, order preserved)",
    }
    existing = out / "manifest.json"
    if args.queries_only and existing.exists():
        old = json.loads(existing.read_text(encoding="utf-8"))
        old.update({k: manifest[k] for k in ("probe_query_file", "probe_query_source")})
        old["queries_encoded_by"] = "scripts/77_build_dense_index_cpu.py --queries-only"
        manifest = old
    existing.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
