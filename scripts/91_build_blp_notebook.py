"""Build a local standalone Colab notebook for an archived retrieval experiment."""
from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import io
import json
from pathlib import Path
import shutil
import zipfile


ROOT = Path(__file__).resolve().parents[1]
COMMON_FILES = (
    "scripts/81_embeddinggemma2.py",
    "scripts/78_unified_benchmark.py",
    "src/dhara/__init__.py",
    "src/dhara/metrics.py",
    "data/processed/probe_questions_v2.jsonl",
    "results/runs/cpu_preflight_20261217.json",
)
PROJECTED_FIELDS = {
    "gold_verified_v3.jsonl": ("qid", "question_bn", "answerable"),
    "dev_retrieval_v4.jsonl": ("qid",),
    "test_retrieval_v4.jsonl": ("qid",),
    "train_retrieval_v6.jsonl": ("qid", "label_source", "positive_chunk_ids"),
    "train_anchor_v1.jsonl": ("gold_provision_ids",),
}


def build_archive(experiment: str) -> bytes:
    files = list(COMMON_FILES)
    if experiment == "hybrid":
        files += ["scripts/83_hybrid_rerank.py", "results/runs/bge_acttitle_candidates_v1.json"]
    data = ROOT / "data/processed"
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_LZMA) as archive:
        for name in files:
            archive.write(ROOT / name, name)
        corpus = data / "corpus_v1.jsonl"
        # The repository already contains the compressed processed corpus.
        source = corpus.open("rb") if corpus.is_file() else gzip.open(corpus.with_suffix(".jsonl.gz"), "rb")
        with source, archive.open("data/processed/corpus_v1.jsonl", "w", force_zip64=True) as destination:
            shutil.copyfileobj(source, destination)
        for name, fields in PROJECTED_FIELDS.items():
            with (data / name).open(encoding="utf-8") as stream:
                projected = (json.dumps({key: row[key] for key in fields}, ensure_ascii=False) + "\n"
                             for row in map(json.loads, stream))
                archive.writestr(f"data/processed/{name}", "".join(projected).encode("utf-8"))

    raw = buffer.getvalue()
    manifest = json.loads((ROOT / "results/embeddinggemma2_standalone_results_v1/embeddinggemma2_index_manifest.json").read_text(encoding="utf-8"))
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        # Prevent the historical notebook from silently running on a changed corpus or question set.
        for name, expected in manifest["inputs_sha256"].items():
            with archive.open(f"data/processed/{name}") as stream:
                digest = hashlib.sha256()
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
                actual = digest.hexdigest()
            if actual != expected:
                raise ValueError(f"Frozen input hash differs for {name}: {actual} (expected {expected})")
        if experiment == "hybrid":
            cache_name = "results/runs/bge_acttitle_candidates_v1.json"
            returned = json.loads((ROOT / "results/hybrid_rerank_v1_qwen_results/manifest.json").read_text(encoding="utf-8"))
            if hashlib.sha256(archive.read(cache_name)).hexdigest() != returned["bge_cache_sha256"]:
                raise ValueError("Cached BGE ranking hash differs from the returned hybrid run")
    return raw


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=("gemma2", "hybrid"), required=True)
    parser.add_argument("--out", type=Path, help="New private standalone notebook path")
    args = parser.parse_args()
    stem = "colab_embeddinggemma2" if args.experiment == "gemma2" else "colab_hybrid_rerank"
    output = args.out or ROOT / "notebooks" / f"{stem}_standalone.ipynb"
    if output.exists():
        parser.error(f"Output already exists: {output}. Choose a new versioned --out path.")
    notebook = json.loads((ROOT / "notebooks/templates" / f"{stem}.template.ipynb").read_text(encoding="utf-8"))
    raw = build_archive(args.experiment)
    encoded = base64.b64encode(raw).decode("ascii")
    payload = "DATA = (\n" + "\n".join(f"    {encoded[i:i + 8192]!r}" for i in range(0, len(encoded), 8192)) + "\n)"
    checksum = hashlib.sha256(raw).hexdigest()
    replaced = 0
    for cell in notebook["cells"]:
        source = "".join(cell["source"])
        if 'DATA = "__DHARA_EMBEDDED_ARCHIVE__"' in source:
            source = source.replace('DATA = "__DHARA_EMBEDDED_ARCHIVE__"', payload)
            source = source.replace("__DHARA_ARCHIVE_SHA256__", checksum)
            cell["source"] = source.splitlines(keepends=True)
            replaced += 1
    if replaced != 1:
        raise ValueError("Notebook template must have exactly one embedded archive cell")
    # Remove the template-only instructions from the generated notebook.
    intro = notebook["cells"][0]["source"]
    if intro[0].startswith("<!-- Generated standalone notebook input template"):
        notebook["cells"][0]["source"] = intro[2:]
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(notebook, stream, ensure_ascii=False, indent=1)
        stream.write("\n")
    print(f"Built {output} ({output.stat().st_size:,} bytes)")
    print(f"Embedded archive SHA-256: {checksum}")
    print("Contains question data. Keep the generated notebook in approved private storage.")


if __name__ == "__main__":
    main()
