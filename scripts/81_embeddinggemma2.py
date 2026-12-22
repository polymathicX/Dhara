"""Encode Dhara's frozen corpus with Google's text-only EmbeddingGemma 2.

Run from the repository root. --pilot times a random sample without scoring it.
Full runs produce the index consumed by scripts/78_unified_benchmark.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

MODEL = "google/embeddinggemma-2"
REVISION = "f9972ac22e696a105c482202646979e33e4b5a1e"
DATA = Path("data/processed")
SHARD = 256


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def document(row: dict) -> str:
    title = row.get("provision_title_bn") or "none"
    return f"title: {title} | text: {row['text_bn']}"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--checkpoint", default=MODEL)
    parser.add_argument("--out", type=Path, default=Path("models/index_embeddinggemma2_v1"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()

    import torch
    import transformers
    import sentence_transformers
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(args.threads)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Enable a GPU runtime before running GPU encoding.")
    # T4 (compute capability 7.5) has no native BF16 support.
    native_bf16 = args.device == "cuda" and torch.cuda.get_device_capability()[0] >= 8
    dtype = "bfloat16" if native_bf16 else "float32"
    paths = [DATA / name for name in ("corpus_v1.jsonl", "probe_questions_v2.jsonl", "gold_verified_v3.jsonl")]
    manifest = {
        "checkpoint": MODEL, "revision": REVISION, "text_only": True,
        "max_seq_length": 512, "dim": 768, "normalized": True,
        "document_template": "title: provision_title_bn (or none) | text: text_bn",
        "query_prompt": "SearchQuery", "dtype": dtype, "device": args.device,
        "batch_size": args.batch_size, "shard_size": SHARD,
        "torch": torch.__version__, "transformers": transformers.__version__,
        "sentence_transformers": sentence_transformers.__version__,
        "inputs_sha256": {p.name: digest(p) for p in paths},
    }
    if not args.pilot:
        args.out.mkdir(parents=True, exist_ok=True)
        config = args.out / "manifest.json"
        if config.exists() and json.loads(config.read_text(encoding="utf-8")) != manifest:
            raise RuntimeError("Existing index configuration differs. Choose a new output path.")
        config.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"Loading {MODEL} on {args.device} ({dtype})", flush=True)
    model = SentenceTransformer(
        args.checkpoint, revision=REVISION if args.checkpoint == MODEL else None,
        device=args.device, config_kwargs={"vision_config": None, "audio_config": None},
        model_kwargs={"dtype": dtype},
    )
    model.max_seq_length = 512

    def encode(texts: list[str], query: bool = False) -> np.ndarray:
        vectors = model.encode(
            texts, prompt_name="SearchQuery" if query else None,
            prompt=None if query else "", batch_size=args.batch_size,
            normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False,
        ).astype(np.float32)
        if vectors.shape != (len(texts), 768) or not np.isfinite(vectors).all():
            raise RuntimeError(f"Invalid embedding output: {vectors.shape}")
        # Renormalize in FP32 after converting from the model's inference dtype.
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if not np.isfinite(norms).all() or np.any(norms == 0):
            raise RuntimeError("Invalid embedding norm")
        return vectors / norms

    corpus, probes, gold = (read_rows(p) for p in paths)
    if args.pilot:
        rng = np.random.default_rng(0)
        sample = rng.choice(len(corpus), size=64, replace=False)
        encode([document(corpus[int(sample[0])])])
        start = time.monotonic()
        encode([document(corpus[int(i)]) for i in sample])
        elapsed = time.monotonic() - start
        report = {**manifest, "sample_size": len(sample), "sample_seed": 0,
                  "elapsed_seconds": elapsed, "docs_per_second": len(sample) / elapsed,
                  "estimated_full_corpus_hours": len(corpus) * elapsed / len(sample) / 3600,
                  "corpus_count": len(corpus), "accuracy_measured": False}
        path = Path("results/runs/embeddinggemma2_cpu_pilot_v1.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2)
        print(json.dumps(report, indent=2), flush=True)
        return

    unanswerable = [r for r in gold if not r["answerable"]]
    shards = args.out / "shards"
    shards.mkdir(exist_ok=True)
    start = time.monotonic()
    for offset in range(0, len(corpus), SHARD):
        batch = corpus[offset:offset + SHARD]
        target = shards / f"{offset // SHARD:04d}.npy"
        if target.exists():
            cached = np.load(target)
            assert cached.shape == (len(batch), 768) and np.isfinite(cached).all()
            continue
        vectors = encode([document(row) for row in batch])
        temporary = target.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            np.save(stream, vectors)
        temporary.replace(target)
        print(f"Encoded {offset + len(batch)}/{len(corpus)} chunks ({time.monotonic() - start:.0f}s)", flush=True)
    embeddings = np.concatenate([np.load(shards / f"{i // SHARD:04d}.npy") for i in range(0, len(corpus), SHARD)])
    np.save(args.out / "embeddings.npy", embeddings)
    (args.out / "chunk_ids.json").write_text(json.dumps([r["chunk_id"] for r in corpus]), encoding="utf-8")
    np.save(args.out / "probe_query_v2.npy", encode([r["question_bn"] for r in probes], query=True))
    np.save(args.out / "unanswerable_query.npy", encode([r["question_bn"] for r in unanswerable], query=True))
    (args.out / "unanswerable_qids.json").write_text(json.dumps([r["qid"] for r in unanswerable]), encoding="utf-8")
    print(f"Index complete: {args.out}", flush=True)


if __name__ == "__main__":
    main()
