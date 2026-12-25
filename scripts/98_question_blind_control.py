"""How far does a fixed list of popular sections go on lay-question statute benchmarks?

    python scripts/98_question_blind_control.py --fetch      # download and verify, then score
    python scripts/98_question_blind_control.py --run-id question_blind_control_v1

The control never reads a question. It ranks sections by how many TRAINING questions
they answered and returns the same list for every test question. If it beats a
retriever, part of that benchmark can be passed without understanding the question,
and any gain from supervised training has to be compared with it.

Four benchmarks, chosen because they differ in how the questions were collected:

    dhara  Bangla newspaper advice columns: every answerable question we could mine
    ilsic  Indian legal forum threads, labels taken from the lawyers' replies (EACL 2026)
    stard  Chinese consultations selected and annotated for the dataset (EMNLP 2024 Findings)
    bsard  Belgian "model" questions written by legal clarification staff (ACL 2022)

Only labels are used, so the run takes seconds and needs no model. Because a longer
training list estimates popularity better, every benchmark is also scored with the
same number of training questions as Dhara has.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import lzma
import math
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dhara.adapter import answer_counts  # noqa: E402
from dhara.provision_eval import cluster_interval, group_folds  # noqa: E402

RAW = Path("data/external/statute_benchmarks")
PROBES = Path("data/processed/probe_questions_v2.jsonl")
CORPUS = Path("data/processed/corpus_v1.jsonl")
BSARD = "https://huggingface.co/datasets/maastrichtlawtech/bsard/resolve/f3ca6a396a47c4a3afd26b766b5abc0a56bb4205/"
STARD = "https://raw.githubusercontent.com/oneal2000/STARD/bae10e1f358685446c3af4b15e7b94724f83bc9e/data/example/"
DRIVE = "https://drive.usercontent.google.com/download?export=download&confirm=t&id="  # linked from github.com/Law-AI/ilsic
FILES = {
    "bsard_questions_train.csv": (BSARD + "questions_train.csv", "ddb76885f9be9d277e08a26498e8f218727bf282ef89bdba706159467cc2ddd3"),
    "bsard_questions_test.csv": (BSARD + "questions_test.csv", "2607fff3deab14a2b915366b49674cb9fde35fabdbc9d41be0aa193dfaef37c8"),
    "stard_qrels.train.tsv": (STARD + "qrels.train.tsv", "f8fe6531287326d06ef541a0e02f16fd59ccf324ce736537aeb9b5208c8a9fc9"),
    "stard_qrels.dev.tsv": (STARD + "qrels.dev.tsv", "3f2cab03a9672b3f1179d7452819a985404a2cafb264f2cf6e4d0b1744b94ba2"),
    "ilsic_lay-train.jsonl.xz": (DRIVE + "1ioG6Xi0ZL-FJcMkJgzNAaUWr1-2eYOGa", "6f998e08b0488c94f096db85395fac1a2f21331f1c2348aaee93d27c7a55a0d8"),
    "ilsic_lay-test.jsonl.xz": (DRIVE + "1o1hxcpY4oubsN52lLZIWS-sK0uy5JU6u", "9f8eab7ba638f4413a3a30d0138c1de34173d5e9425bbfa1b9ef4d3ebdddf37d"),
    "ilsic_section-formal-texts.json": (DRIVE + "1uLfz2PFvmdqvWNBY7aaJf6C9ehy9IMUm", "68eb172d2b856f9ad71c4ad24cbdd4b1c827a33c8569571bd69cf34e30cce111"),
    "ilsic_syn-train.jsonl.xz": (DRIVE + "1NleJTCTb9vOWYwfst3bHcasi4cHnS6yP", "c3daea4dd5d8520aa7fcce8672cf762d747409dcc236a5a1a1a4a548f35723a7"),
}
K = 10
TIE_SEEDS = 50


def fetch() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for name, (url, _) in FILES.items():
        path = RAW / name
        if not path.exists():
            request = urllib.request.Request(url, headers={"User-Agent": "academic-research/1.0"})
            with urllib.request.urlopen(request, timeout=120) as stream:
                path.write_bytes(stream.read())


def verify() -> None:
    for name, (_, expected) in FILES.items():
        path = RAW / name
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing. Run with --fetch.")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {path}: {actual}, expected {expected}")


def load() -> dict[str, dict]:
    """name -> train/test label lists, corpus size, and cross-validation groups for Dhara."""
    def bsard(name):
        with (RAW / name).open(encoding="utf-8") as fh:
            return [(row["id"], row["article_ids"].split(",")) for row in csv.DictReader(fh)]

    def stard(name):
        rows = defaultdict(list)
        for line in (RAW / name).read_text(encoding="utf-8").splitlines():
            fields = line.split()  # train is TREC style (query 0 article 1), dev is query, article
            rows[fields[0]].append(fields[2] if len(fields) == 4 else fields[1])
        return list(rows.items())

    def ilsic(name):
        with lzma.open(RAW / name, "rt", encoding="utf-8") as fh:
            return [(str(i), json.loads(line)["answer"]) for i, line in enumerate(fh)]

    probes = [json.loads(line) for line in PROBES.read_text(encoding="utf-8").splitlines() if line.strip()]
    provisions = set()
    with CORPUS.open(encoding="utf-8") as fh:
        for line in fh:
            provisions.add(json.loads(line)["provision_id"])
    sections = json.loads((RAW / "ilsic_section-formal-texts.json").read_text(encoding="utf-8"))
    return {
        "dhara": {"all": [(p["qid"], p["gold_provision_ids"]) for p in probes], "corpus": len(provisions),
                  "groups": [p["qid"].rsplit("_", 1)[0] for p in probes]},
        "ilsic": {"train": ilsic("ilsic_lay-train.jsonl.xz"), "test": ilsic("ilsic_lay-test.jsonl.xz"), "corpus": len(sections)},
        "stard": {"train": stard("stard_qrels.train.tsv"), "test": stard("stard_qrels.dev.tsv"), "corpus": 55348},
        "bsard": {"train": bsard("bsard_questions_train.csv"), "test": bsard("bsard_questions_test.csv"), "corpus": 22633},
    }


def score_list(train: list[list[str]], test: list[list[str]]) -> dict[str, np.ndarray]:
    """Per-question scores of the most cited training sections, averaged over random orders of tied sections."""
    names = sorted({a for labels in train for a in labels})
    index = {a: i for i, a in enumerate(names)}
    counts = answer_counts([[index[a] for a in labels] for labels in train], len(names))
    out = {m: np.zeros(len(test)) for m in ("hit10", "recall10", "ndcg10")}
    for seed in range(TIE_SEEDS):
        order = np.argsort(-(counts + 1e-6 * np.random.default_rng(seed).random(len(names))))[:K]
        top = [names[i] for i in order]
        for i, labels in enumerate(test):
            gold = set(labels)
            gains = [a in gold for a in top]
            out["hit10"][i] += any(gains)
            out["recall10"][i] += sum(gains) / len(gold)
            out["ndcg10"][i] += (sum(g / math.log2(r + 2) for r, g in enumerate(gains))
                                 / sum(1 / math.log2(r + 2) for r in range(min(K, len(gold)))))
    return {m: v / TIE_SEEDS for m, v in out.items()}


def micro_f1(train: list[list[str]], test: list[list[str]], k: int) -> float:
    """Set-based micro-F1 of always predicting the k most cited statutes (the metric ILSIC reports)."""
    names = sorted({a for labels in train for a in labels})
    index = {a: i for i, a in enumerate(names)}
    counts = answer_counts([[index[a] for a in labels] for labels in train], len(names))
    top = {names[i] for i in np.argsort(-counts, kind="stable")[:k]}
    hits = sum(len(top & set(labels)) for labels in test)
    precision, recall = hits / (k * len(test)), hits / sum(len(set(labels)) for labels in test)
    return 2 * precision * recall / (precision + recall)


def summarize(scores: dict, groups: list[str]) -> dict:
    return {m: cluster_interval(v, groups) for m, v in scores.items()}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fetch", action="store_true", help="download missing files first")
    parser.add_argument("--run-id", default="question_blind_control_v1")
    args = parser.parse_args()
    out = Path("results/runs") / f"{args.run_id}.json"
    if out.exists():
        raise FileExistsError(f"Frozen output exists: {out}. Choose a new --run-id.")
    if args.fetch:
        fetch()
    verify()

    data = load()
    dhara = data["dhara"]
    fold = group_folds(dhara["groups"])
    matched = round(np.mean([(fold != k).sum() for k in range(5)]))
    report, per_query = {}, {}
    for name, d in data.items():
        if name == "dhara":
            labels = [a for _, a in d["all"]]
            scores = {m: np.zeros(len(labels)) for m in ("hit10", "recall10", "ndcg10")}
            for k in range(5):
                inside, held = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
                part = score_list([labels[i] for i in inside], [labels[i] for i in held])
                for m in scores:
                    scores[m][held] = part[m]
            train_labels, ids, groups, sets = labels, [q for q, _ in d["all"]], d["groups"], {"matched": scores}
        else:
            train_labels, test_labels = [a for _, a in d["train"]], [a for _, a in d["test"]]
            pick = np.random.default_rng(0).permutation(len(train_labels))[:matched]
            sets = {"matched": score_list([train_labels[i] for i in pick], test_labels), "all": score_list(train_labels, test_labels)}
            ids = groups = [q for q, _ in d["test"]]
        counts = np.sort(np.unique([a for labels in train_labels for a in set(labels)], return_counts=True)[1])[::-1]
        report[name] = {
            "training_questions": len(train_labels), "test_questions": len(ids), "corpus": d["corpus"],
            "labels_on_ten_most_cited": round(float(counts[:10].sum() / counts.sum()), 4), "distinct_cited": len(counts),
            "question_blind": {size: summarize(s, groups) for size, s in sets.items()},
        }
        if name == "ilsic":
            report[name]["micro_f1_constant_list"] = {f"top{k}": round(micro_f1(train_labels, test_labels, k), 4) for k in (1, 3, 5, 10)}
        per_query[name] = [{"id": q, **{f"{m}_{size}": round(float(s[m][i]), 4) for size, s in sets.items() for m in s}} for i, q in enumerate(ids)]
        line = report[name]["question_blind"]["matched"]
        print(f"{name:6s} corpus {d['corpus']:6d}  top-10 share {report[name]['labels_on_ten_most_cited']:.3f}  "
              f"Hit@10 {line['hit10']['mean']:.3f} {line['hit10']['ci95']}  nDCG@10 {line['ndcg10']['mean']:.3f}")
    print("ILSIC micro-F1 of a constant list:", report["ilsic"]["micro_f1_constant_list"])

    out.write_text(json.dumps({
        "run_id": args.run_id, "script": "scripts/98_question_blind_control.py",
        "what": "Sections ranked by training frequency; the question is never read.",
        "matched_training_questions": int(matched), "cutoff": K, "tie_orders_averaged": TIE_SEEDS,
        "dhara_split": "5 folds grouped by source case, seed 0",
        "sources": {name: {"url": url, "sha256": digest} for name, (url, digest) in FILES.items()},
        "results": report, "per_query": per_query,
    }, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
