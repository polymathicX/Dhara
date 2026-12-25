"""Do answered questions help only when the same section comes up again? Four benchmarks.

    python scripts/103_answered_before.py --fetch             # two statute corpora, 54 MB
    python scripts/103_answered_before.py --encode            # once; an hour or more on a CPU
    python scripts/103_answered_before.py --run-id <new_id>

One property of a test question can be read from the labels alone: was any of its
sections already the answer to a training question? We count how large that share is
after 25, 50, 100, ... answered questions, and compare the adapter with the frozen
retriever separately on questions where the answer is yes and where it is no.

    dhara   Bangla advice columns      BGE-M3                 5 folds by source case
    ilsic   Indian legal forum         BGE-small-en           official split
    stard   Chinese consultations      multilingual-e5-small  5 random folds, as in its paper
    bsard   Belgian model questions    multilingual-e5-small  official split

The encoders differ because this was run on a CPU. To use one encoder everywhere, run
`--encode --model BAAI/bge-m3 --device cuda`, then `--model BAAI/bge-m3 --run-id <new>`.
Compare a benchmark with its own baseline, never one benchmark's score with another's.
Settings are chosen by 4-fold cross-validation inside the training questions, on at most
3,000 of them. `move_only` is the adapter without its votes. At full training size two
simple controls are scored as well: a fixed list of the most common sections, and a vote
of the most similar training questions.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import lzma
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dhara.adapter import AnsweredQuestionAdapter, question_blind_scores  # noqa: E402
from dhara.provision_eval import METRICS as ALL_METRICS, ProvisionIndex, cluster_interval, group_folds  # noqa: E402

RAW = Path("data/external/statute_benchmarks")
ILSIC_VECTORS = Path("models/ilsic_bge_small_en")
MODEL = "intfloat/multilingual-e5-small"
STARD = "https://raw.githubusercontent.com/oneal2000/STARD/bae10e1f358685446c3af4b15e7b94724f83bc9e/data/"
FILES = {
    "bsard_articles.csv": ("https://huggingface.co/datasets/maastrichtlawtech/bsard/resolve/f3ca6a396a47c4a3afd26b766b5abc0a56bb4205/articles.csv",
                           "8bbc68453638f446ad35647d61ba271a8fbea481ae5b3de761c84f71ba30deb6"),
    "stard_corpus.jsonl": (STARD + "corpus.jsonl", "15c77a1333d947ec88cf4cb4c99d70dafd946ec91d35f2bbc77824817c7f7fa4"),
    "stard_queries.json": (STARD + "queries.json", "e64dcdbda5d2b734a7242253620dcf5e8325a3d726f0ca0a86e9b3664b8ba644"),
}
GRID = {"ridge": (0.1, 1.0), "width": (0.2, 0.3, 0.4, 0.6), "vote": (0.0, 0.1, 0.2, 0.4, 0.8), "neighbours": (3, 5, 10, 20)}
SIZES, DRAWS, QUESTIONS_FOR_SETTINGS = (25, 50, 100, 200, 400, 800), 3, 3000
VARIANTS, METRICS = ("adapter", "move_only"), ("hit10", "ndcg10")


def import_script(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def vector_dir(model: str) -> Path:
    return Path("models/benchmarks_me5_small") if model == MODEL else Path("models") / ("benchmarks_" + model.split("/")[-1].lower().replace("-", "_").replace(".", "_"))


def fetch() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for name, (url, _) in FILES.items():
        if not (RAW / name).exists():
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "academic-research/1.0"}), timeout=300) as stream:
                (RAW / name).write_bytes(stream.read())


def verify() -> None:
    for name, (_, expected) in FILES.items():
        if hashlib.sha256((RAW / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {RAW / name}")


def texts() -> dict[str, dict]:
    """Section IDs and texts, and the question text of every ID used in the splits."""
    csv.field_size_limit(10**9)
    with (RAW / "bsard_articles.csv").open(encoding="utf-8", newline="") as fh:
        articles = list(csv.DictReader(fh))
    questions = {}
    for part in ("train", "test"):
        with (RAW / f"bsard_questions_{part}.csv").open(encoding="utf-8", newline="") as fh:
            questions |= {row["id"]: row["question"] for row in csv.DictReader(fh)}
    corpus = [json.loads(line) for line in (RAW / "stard_corpus.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    queries = json.loads((RAW / "stard_queries.json").read_text(encoding="utf-8"))
    formal = json.loads((RAW / "ilsic_section-formal-texts.json").read_text(encoding="utf-8"))
    forum = {}
    for part in ("train", "test"):
        with lzma.open(RAW / f"ilsic_lay-{part}.jsonl.xz", "rt", encoding="utf-8") as fh:
            forum |= {f"{part}{i}": json.loads(line)["instruction"] for i, line in enumerate(fh)}
    return {
        "ilsic": {"ids": list(formal), "sections": [f"{n}. {t}" for n, t in formal.items()], "questions": forum},
        "bsard": {"ids": [r["id"] for r in articles], "sections": [f"{r['description']} {r['article']}".strip() for r in articles], "questions": questions},
        "stard": {"ids": [str(r["id"]) for r in corpus], "sections": [f"{r['name']} {r['content']}".strip() for r in corpus],
                  "questions": {str(q["query_id"]): q["问题"] for q in queries}},
    }


def encode(name_of_model: str, device: str, only: list[str]) -> None:
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(4)
    out = vector_dir(name_of_model)
    out.mkdir(parents=True, exist_ok=True)
    model = SentenceTransformer(name_of_model, device=device)
    model.max_seq_length = 512
    query, passage = ("query: ", "passage: ") if "e5" in name_of_model.lower() else ("", "")
    for name, data in texts().items():
        if name not in only or (name == "ilsic" and name_of_model == MODEL):
            continue  # the CPU run uses the English encoder of scripts/101 for ILSIC
        for kind, prefix, rows in (("questions", query, list(data["questions"].values())), ("sections", passage, data["sections"])):
            path = out / f"{name}_{kind}.npy"
            if path.exists():
                continue
            started = time.time()
            np.save(path, model.encode([prefix + t for t in rows], batch_size=32, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False).astype(np.float32))
            print(f"{name} {kind}: {len(rows)} in {time.time() - started:.0f} s", flush=True)


def load(name: str, splits: dict, vectors_in: Path) -> dict:
    """index, training and test vectors with section rows, bootstrap groups and folds."""
    if name == "dhara":
        s = import_script("adapter_study", "100_answered_question_adapter.py").Study()
        folds = group_folds(s.case)
        return {"index": s.index, "q": s.q, "gold": s.gold, "groups": s.case.tolist(), "ids": [p["qid"] for p in s.probes], "cases": s.case,
                "splits": [(np.flatnonzero(folds != k), np.flatnonzero(folds == k)) for k in range(5)]}
    train, test = splits[name]["train"], splits[name]["test"]
    if name == "ilsic" and not (vectors_in / "ilsic_sections.npy").exists():
        names = list(json.loads((RAW / "ilsic_section-formal-texts.json").read_text(encoding="utf-8")))
        sections = np.load(ILSIC_VECTORS / "sections.npy")
        q = np.concatenate([np.load(ILSIC_VECTORS / "train.npy"), np.load(ILSIC_VECTORS / "test.npy")])
    else:
        data = texts()[name]
        names, sections, vectors = data["ids"], np.load(vectors_in / f"{name}_sections.npy"), np.load(vectors_in / f"{name}_questions.npy")
        at = {qid: i for i, qid in enumerate(data["questions"])}
        q = vectors if name == "ilsic" else vectors[[at[qid] for qid, _ in train + test]]  # ilsic rows are already train, then test
    index = ProvisionIndex.from_chunks(sections, names, ["-"] * len(names), ["-"] * len(names))
    gold = [np.array(sorted({index.position[a] for a in labels if a in index.position}), dtype=int) for _, labels in train + test]
    usable = np.array([len(g) > 0 for g in gold])
    rows = np.arange(len(gold))
    groups = [f"train{i}" for i in range(len(train))] + [f"test{i}" for i in range(len(test))]
    if name == "stard":  # the published split is only an example; the paper cross-validates over all questions
        fold = group_folds(groups)
        parts = [(rows[(fold != k) & usable], rows[(fold == k) & usable]) for k in range(5)]
    else:
        parts = [(rows[: len(train)][usable[: len(train)]], rows[len(train):][usable[len(train):]])]
    return {"index": index, "q": q, "gold": gold, "groups": groups, "ids": groups, "cases": np.array(groups), "splits": parts}


def nearest_scores(d: dict, train: np.ndarray, queries: np.ndarray, neighbours: int) -> np.ndarray:
    """The most similar training questions vote for their sections, weighted by cosine; the document index breaks ties."""
    out = 1e-3 * d["index"].scores(queries)
    for row, similarity in zip(out, queries @ d["q"][train].T):
        for j in np.argsort(-similarity)[:neighbours]:
            row[d["gold"][train[j]]] += similarity[j]
    return out


def metrics_of(d: dict, scores: np.ndarray, questions: np.ndarray) -> dict:
    out = {m: np.zeros(len(questions)) for m in (*ALL_METRICS, "rank")}
    d["index"].fill_metrics(out, scores, [np.unique(d["gold"][i]) for i in questions], 0, with_acts=False)
    return out


def choose_neighbours(d: dict, train: np.ndarray) -> int:
    train = np.sort(np.random.default_rng(0).permutation(train)[:QUESTIONS_FOR_SETTINGS])
    inner = group_folds(d["cases"][train], 4, seed=1)
    value = {k: sum(metrics_of(d, nearest_scores(d, train[inner != h], d["q"][train[inner == h]], k), train[inner == h])["ndcg10"].sum() for h in range(4)) for k in GRID["neighbours"]}
    return max(value, key=value.get)


def choose(d: dict, target: np.ndarray, train: np.ndarray) -> tuple[float, float, float]:
    """Ridge, width and vote with the best nDCG@10 in 4 folds of the training questions."""
    train = np.sort(np.random.default_rng(0).permutation(train)[:QUESTIONS_FOR_SETTINGS])
    inner, value = group_folds(d["cases"][train], 4, seed=1), {}
    for h in range(4):
        fit, held = train[inner != h], train[inner == h]
        for ridge, width in product(GRID["ridge"], GRID["width"]):
            adapter = AnsweredQuestionAdapter.fit(d["q"][fit], [d["gold"][i] for i in fit], target, ridge, width, 1.0)
            rows, votes = adapter.votes(d["q"][held])
            parts = d["index"].evaluate_many(adapter.transform(d["q"][held]), [d["gold"][i] for i in held], {v: (rows, v * votes) for v in GRID["vote"]}, with_acts=False)
            for v, part in parts.items():
                value.setdefault((ridge, width, v), []).append(part["ndcg10"].sum())
    return max(value, key=lambda key: sum(value[key]))


def measure(d: dict) -> tuple[dict, dict]:
    index, target = d["index"], d["index"].centroids()
    tested = np.concatenate([test for _, test in d["splits"]])
    zero = {}
    base = index.evaluate(d["q"][tested], [d["gold"][i] for i in tested])
    for m in METRICS:
        zero[m] = np.zeros(len(d["q"]))
        zero[m][tested] = base[m]
    settings = [choose(d, target, train) for train, _ in d["splits"]]
    smallest = min(len(train) for train, _ in d["splits"])
    groups = [d["groups"][i] for i in tested]
    out, last = {}, {}
    for size in [n for n in SIZES if n < smallest] + ["all"]:
        draws = 1 if size == "all" else DRAWS
        seen = np.zeros((draws, len(d["q"])))
        got = {f"{v}/{m}": np.zeros((draws, len(d["q"]))) for v in VARIANTS for m in METRICS}
        for draw in range(draws):
            for k, ((train, test), chosen) in enumerate(zip(d["splits"], settings)):
                rows = train if size == "all" else np.random.default_rng(100 * draw + k).permutation(train)[:size]
                answered = np.zeros(len(index.names), dtype=bool)
                for i in rows:
                    answered[d["gold"][i]] = True
                seen[draw, test] = [answered[d["gold"][i]].any() for i in test]
                adapter = AnsweredQuestionAdapter.fit(d["q"][rows], [d["gold"][i] for i in rows], target, *chosen)
                parts = index.evaluate_many(adapter.transform(d["q"][test]), [d["gold"][i] for i in test], {"adapter": adapter.votes(d["q"][test]), "move_only": 0.0}, with_acts=False)
                for v, part in parts.items():
                    for m in METRICS:
                        got[f"{v}/{m}"][draw, test] = part[m]
        if size == "all":
            for (train, test), neighbours in zip(d["splits"], [choose_neighbours(d, train) for train, _ in d["splits"]]):
                blind = question_blind_scores([d["gold"][i] for i in train], len(index.names))
                for name, scores in (("question_blind", np.tile(blind, (len(test), 1))), ("nearest_questions", nearest_scores(d, train, d["q"][test], neighbours))):
                    for m, x in metrics_of(d, scores, test).items():
                        if m in METRICS:
                            got.setdefault(f"{name}/{m}", np.zeros((1, len(d["q"]))))[0, test] = x
        seen = seen[:, tested]
        entry = {"training_questions": round(float(np.mean([len(t) for t, _ in d["splits"]]))) if size == "all" else size,
                 "answered_before": cluster_interval(seen.mean(axis=0), groups)}
        for key, values in got.items():
            gain = values[:, tested] - zero[key.split("/")[1]][tested]
            entry[key] = {"value": cluster_interval(values[:, tested], groups), "gain": cluster_interval(gain, groups)}
            for label, member in (("gain_if_answered_before", seen), ("gain_if_never_answered", 1 - seen)):
                weight = member.mean(axis=0)
                mean = np.divide((gain * member).mean(axis=0), weight, out=np.zeros(len(tested)), where=weight > 0)
                entry[key][label] = cluster_interval(mean, groups, weights=weight)
        out[str(size)] = entry
        last = {"answered_before": seen[0], **{key: values[0, tested] for key, values in got.items()}, **{f"zero_shot/{m}": zero[m][tested] for m in zero}}
    report = {"questions": len(tested), "sections": len(index.names), "settings_per_split": settings,
              "zero_shot": {m: cluster_interval(zero[m][tested], groups) for m in zero}, "by_training_size": out}
    return report, {"ids": [d["ids"][i] for i in tested], **last}


def run_one(name: str, splits: dict, vectors_in: Path) -> tuple[dict, dict]:
    return measure(load(name, splits, vectors_in))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--encode", action="store_true", help="encode the Belgian and Chinese texts and stop")
    parser.add_argument("--model", default=MODEL, help="on a GPU use BAAI/bge-m3 for all benchmarks")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--only", nargs="+", choices=("dhara", "ilsic", "stard", "bsard"), default=["dhara", "ilsic", "stard", "bsard"])
    parser.add_argument("--run-id")
    args = parser.parse_args()
    if args.fetch:
        fetch()
    verify()
    if args.encode:
        encode(args.model, args.device, args.only)
        return
    if not args.run_id:
        parser.error("--run-id is required to score")
    out_path = Path("results/runs") / f"{args.run_id}.json"
    if out_path.exists():
        raise FileExistsError(f"Frozen output exists: {out_path}. Choose a new --run-id.")
    control = import_script("question_blind", "98_question_blind_control.py")
    control.verify()
    splits = control.load()
    started, results, per_query = time.time(), {}, {}
    vectors_in = vector_dir(args.model)
    with ProcessPoolExecutor(2) as pool:
        parts = {name: pool.submit(run_one, name, splits, vectors_in) for name in args.only}
    for name in args.only:
        report, rows = parts[name].result()
        results[name] = report
        per_query[name] = [{"id": rows["ids"][i], **{k: round(float(v[i]), 4) for k, v in rows.items() if k != "ids"}} for i in range(len(rows["ids"]))]
        print(f"{name}: n={report['questions']}, zero-shot Hit@10 {report['zero_shot']['hit10']['mean']:.3f}, settings {report['settings_per_split']}")
        for entry in report["by_training_size"].values():
            a, b = entry["adapter/hit10"], entry["move_only/hit10"]
            print(f"   {entry['training_questions']:5d} answered: {entry['answered_before']['mean']:.3f} of test questions seen before | adapter {a['gain']['mean']:+.3f} {a['gain']['ci95']}"
                  f"  seen {a['gain_if_answered_before']['mean']:+.3f} {a['gain_if_answered_before']['ci95']}  unseen {a['gain_if_never_answered']['mean']:+.3f} {a['gain_if_never_answered']['ci95']}"
                  f" | move only {b['gain']['mean']:+.3f}  seen {b['gain_if_answered_before']['mean']:+.3f}  unseen {b['gain_if_never_answered']['mean']:+.3f}", flush=True)
        print("   " + "  ".join(f"{k} {entry[f'{k}/hit10']['value']['mean']:.3f}" for k in ("question_blind", "nearest_questions", "move_only", "adapter")))
    out_path.write_text(json.dumps({
        "run_id": args.run_id, "script": "scripts/103_answered_before.py", "status": "exploratory",
        "encoders": {"dhara": "BAAI/bge-m3", "ilsic": args.model if (vectors_in / "ilsic_sections.npy").exists() else "BAAI/bge-small-en-v1.5", "stard": args.model, "bsard": args.model},
        "grid": GRID, "order_of_settings": "ridge, width, vote", "draws_averaged_below_full_size": DRAWS,
        "interval": "95% percentile bootstrap, 10,000 samples, over source cases (Dhara) or questions; values and gains below full size also resample the training draws",
        "sources": {name: {"url": url, "sha256": digest} for name, (url, digest) in FILES.items()},
        "results": results, "per_query_all_training_questions": per_query, "seconds": round(time.time() - started),
    }, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    print(f"wrote {out_path} after {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
