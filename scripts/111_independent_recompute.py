"""Recompute two main results without any code of this project.

    python scripts/111_independent_recompute.py --run-id independent_recompute_sifat_v1     # a few minutes on a CPU

Nothing is imported from src/dhara or from another script, on purpose: an error in the
shared modules would otherwise repeat itself here. Only numpy, scipy and the files are used.

primary     adapter minus frozen on the 95 development articles, from `per_query` of
            demand_rehearsal_v2: mean, bootstrap interval, and the p-value of the sign-flip
            test. The p-value is exact (all 2^n sign patterns, by convolution), while the
            project draws 20,000 patterns.
articles    the same scores again from the vectors and the labels, so that `per_query` itself
            is checked, and not only the statistics on top of it
removal     BSARD: for every test question, leave out the training questions about the same
            section and solve the whole system again. scripts/108 never refits; it updates one
            inverse. Also without equally many other questions, nearest and random.

The reserved advocate articles are not read.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import bootstrap

RUNS = Path("results/runs")
RAW = Path("data/external/statute_benchmarks")
BSARD_VECTORS = Path("models/benchmarks_me5_small")
DHARA_INDEX = Path("models/index_bge_m3_acttitle_v1")
PROCESSED = Path("data/processed")
RANDOM_DRAWS = 5


def interval(differences: np.ndarray, seed: int = 20261226) -> dict:
    """Mean with percentile and BCa bootstrap intervals from scipy, with a seed the project does not use."""
    out = {"n": len(differences), "mean": round(float(differences.mean()), 4)}
    for method in ("percentile", "BCa"):
        r = bootstrap((differences,), np.mean, n_resamples=20_000, method=method, rng=np.random.default_rng(seed)).confidence_interval
        out[f"ci95_{method}"] = [round(float(r.low), 4), round(float(r.high), 4)]
    return out


def exact_sign_flip_p(differences: np.ndarray, unit: float = 0.5) -> float:
    """Two-sided p-value over all sign patterns, for differences that are multiples of `unit`."""
    steps = np.rint(differences / unit).astype(int)
    if not np.allclose(steps * unit, differences):
        raise ValueError("differences are not multiples of the unit")
    chance = np.array([1.0])  # distribution of the signed sum, centred
    for s in np.abs(steps[steps != 0]):
        chance = (np.r_[chance, np.zeros(2 * s)] + np.r_[np.zeros(2 * s), chance]) / 2
    sums = np.arange(len(chance)) - len(chance) // 2
    return float(chance[np.abs(sums) >= abs(steps.sum())].sum())


class KernelAdapter:
    """The adapter as its docstring describes it: one kernel ridge system for the move and for the votes."""

    def __init__(self, questions, answers, section_targets, ridge, width, vote, scale=None):
        self.questions, self.vote = questions.astype(np.float64), vote
        targets = np.stack([section_targets[list(a)].mean(axis=0) for a in answers])
        targets /= np.linalg.norm(targets, axis=1, keepdims=True)
        self.sections = sorted({s for a in answers for s in a})
        where = {s: i for i, s in enumerate(self.sections)}
        indicator = np.zeros((len(answers), len(self.sections)))
        for i, a in enumerate(answers):
            indicator[i, [where[s] for s in a]] = 1
        self.scale = width * median_distance(self.questions) if scale is None else scale
        gram = np.exp((self.questions @ self.questions.T - 1) / self.scale)
        factor = cho_factor(gram + ridge * np.eye(len(gram)), lower=True)
        self.move, self.votes = cho_solve(factor, targets - self.questions), cho_solve(factor, indicator)

    def scores(self, query: np.ndarray, section_score) -> tuple[np.ndarray, np.ndarray]:
        """Scores of every section for one question: moved only, and moved with votes."""
        k = np.exp((self.questions @ query - 1) / self.scale)
        moved = query + k @ self.move
        plain = section_score(moved / np.linalg.norm(moved))
        voted = plain.copy()
        voted[self.sections] += self.vote * np.maximum(0, k @ self.votes)
        return plain, voted


def median_distance(q: np.ndarray) -> float:
    return float(np.median(1 - (q @ q.T)[np.triu_indices(len(q), 1)]))


def hit_and_ndcg(scores: np.ndarray, gold: set[int]) -> tuple[float, float]:
    """Hit@10 and nDCG@10 with binary relevance, from the ten best sections."""
    top = np.argsort(-scores, kind="stable")[:10]
    found = np.array([s in gold for s in top])
    discount = 1 / np.log2(np.arange(2, 12))
    return float(found.any()), float((found * discount).sum() / discount[: min(10, len(gold))].sum())


def primary(run: dict) -> dict:
    """From the saved per-question scores. An article's score is the mean of its two views."""
    views = ("advocate_title", "advocate_title_opening")
    out = {}
    for m in ("hit10", "ndcg10"):
        d = np.array([np.mean([row[v]["adapter"][m] - row[v]["zero_shot"][m] for v in views]) for row in run["per_query"]])
        out[m] = interval(d)
        if m == "hit10":
            out[m] |= {"exact_sign_flip_p": exact_sign_flip_p(d), "articles_better": int((d > 0).sum()), "articles_worse": int((d < 0).sum()), "articles_equal": int((d == 0).sum())}
    frozen = run["results"]["mean_of_views"]["contrasts"]["adapter - zero_shot"]
    return {"recomputed": out, "frozen_run": {"hit10": frozen["hit10"], "ndcg10": frozen["ndcg10"], "p": frozen["holm_p"]}}


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def articles(run: dict) -> dict:
    """Frozen retriever and adapter on the development articles, from vectors and labels."""
    provision_of = {row["chunk_id"]: row["provision_id"] for row in read_jsonl(PROCESSED / "corpus_v1.jsonl")}
    chunk_provision = [provision_of[c] for c in json.loads((DHARA_INDEX / "chunk_ids.json").read_text(encoding="utf-8"))]
    names = sorted(set(chunk_provision))
    number = {p: i for i, p in enumerate(names)}
    of_chunk = np.array([number[p] for p in chunk_provision])
    chunks = np.load(DHARA_INDEX / "embeddings.npy").astype(np.float64)
    centre = np.zeros((len(names), chunks.shape[1]))
    np.add.at(centre, of_chunk, chunks)
    centre /= np.linalg.norm(centre, axis=1, keepdims=True)

    def section_score(query: np.ndarray) -> np.ndarray:
        best = np.full(len(names), -np.inf)
        np.maximum.at(best, of_chunk, chunks @ query)
        return best

    asked = read_jsonl(PROCESSED / "probe_questions_v2.jsonl")
    settings = run["config"]["settings"]["adapter"]
    adapter = KernelAdapter(np.load(DHARA_INDEX / "probe_query_v2.npy"), [sorted({number[p] for p in q["gold_provision_ids"]}) for q in asked], centre, **settings)
    items = {r["item_id"]: r for r in read_jsonl(PROCESSED / "advocate_citations_v1.jsonl") if r["kind"] == "article" and r["part"] == "development"}
    disagree, gains = [], np.zeros(len(run["per_query"]))
    for view in ("advocate_title", "advocate_title_opening"):
        at = {name: i for i, name in enumerate(json.loads((DHARA_INDEX / f"{view}_query.json").read_text(encoding="utf-8")))}
        vectors = np.load(DHARA_INDEX / f"{view}_query.npy").astype(np.float64)
        for i, row in enumerate(run["per_query"]):
            query, gold = vectors[at[row["item_id"]]], {number[p] for p in items[row["item_id"]]["cited_provision_ids"]}
            got = {"zero_shot": hit_and_ndcg(section_score(query), gold), "adapter": hit_and_ndcg(adapter.scores(query, section_score)[1], gold)}
            gains[i] += (got["adapter"][0] - got["zero_shot"][0]) / 2
            for system, (hit, ndcg) in got.items():
                saved = row[view][system]
                if hit != saved["hit10"] or abs(ndcg - saved["ndcg10"]) > 1e-3:
                    disagree.append({"item_id": row["item_id"], "view": view, "system": system, "recomputed": [hit, round(ndcg, 4)], "saved": [saved["hit10"], saved["ndcg10"]]})
    return {"articles": len(gains), "scores_compared": 4 * len(gains), "scores_that_disagree": disagree, "hit10_gain": interval(gains), "exact_sign_flip_p": exact_sign_flip_p(gains)}


def bsard() -> dict:
    csv.field_size_limit(10**9)
    def table(name):
        with (RAW / name).open(encoding="utf-8", newline="") as fh:
            return list(csv.DictReader(fh))
    number = {row["id"]: i for i, row in enumerate(table("bsard_articles.csv"))}
    train, test = table("bsard_questions_train.csv"), table("bsard_questions_test.csv")
    vectors, sections = (np.load(BSARD_VECTORS / f"bsard_{kind}.npy").astype(np.float64) for kind in ("questions", "sections"))
    if len(vectors) != len(train) + len(test) or len(sections) != len(number):
        raise ValueError("vectors do not match the published files")
    gold = [sorted({number[a] for a in row["article_ids"].split(",")}) for row in train + test]
    return {"sections": sections / np.linalg.norm(sections, axis=1, keepdims=True), "q": vectors, "gold": gold, "n_train": len(train), "ids": [r["id"] for r in train + test]}


def removal(d: dict, settings: tuple[float, float, float], saved: dict) -> dict:
    """Fit again for every test question that shares a section with a training question."""
    ridge, width, vote = settings
    n, q, gold = d["n_train"], d["q"], d["gold"]
    full_scale = width * median_distance(q[:n])
    score = lambda query: d["sections"] @ query  # noqa: E731
    everything = KernelAdapter(q[:n], gold[:n], d["sections"], ridge, width, vote)
    names = ["frozen", *(f"{v}/{c}" for c in ("all", "same_section", "nearest_others", "random_others", "same_section, width of the smaller set") for v in ("move_only", "adapter"))]
    got, tested, removed = {name: [] for name in names}, [], []
    rng = np.random.default_rng(20261226)

    def fit_without(gone: np.ndarray, scale) -> KernelAdapter:
        keep = np.setdiff1d(np.arange(n), gone)
        return KernelAdapter(q[keep], [gold[i] for i in keep], d["sections"], ridge, width, vote, scale)

    for t in range(n, len(q)):
        wanted = set(gold[t])
        same = np.array([i for i in range(n) if wanted & set(gold[i])], dtype=int)
        if not len(same):
            continue
        others = np.setdiff1d(np.arange(n), same)
        nearest = others[np.argsort(-(q[others] @ q[t]), kind="stable")[: len(same)]]
        tested.append(t)
        removed.append(len(same))
        got["frozen"].append(hit_and_ndcg(score(q[t]), wanted))
        sets = {"all": [everything], "same_section": [fit_without(same, full_scale)], "nearest_others": [fit_without(nearest, full_scale)],
                "random_others": [fit_without(rng.choice(others, min(len(same), len(others)), replace=False), full_scale) for _ in range(RANDOM_DRAWS)],
                "same_section, width of the smaller set": [fit_without(same, None)]}
        for condition, fits in sets.items():
            parts = [[hit_and_ndcg(s, wanted) for s in fit.scores(q[t], score)] for fit in fits]
            for v, pair in zip(("move_only", "adapter"), np.mean(parts, axis=0)):
                got[f"{v}/{condition}"].append(tuple(pair))
    got = {name: np.array(rows) for name, rows in got.items()}
    if [f"test{t - n}" for t in tested] != saved["id"] or removed != saved["removed"]:
        raise ValueError("the test questions or the number of removed questions differ from the frozen run")
    out = {"settings": {"ridge": ridge, "width": width, "vote": vote}, "test_questions_with_a_shared_section": len(tested), "removed_median": float(np.median(removed)),
           "refits": len(tested) * (3 + RANDOM_DRAWS), "frozen_hit10": round(float(got["frozen"][:, 0].mean()), 4), "gain": {}}
    for name in names[1:]:
        entry = {m: interval(got[name][:, j] - got["frozen"][:, j]) for j, m in enumerate(("hit10", "ndcg10"))}
        if f"{name}/hit10" in saved:
            for j, m in enumerate(("hit10", "ndcg10")):
                theirs = np.array(saved[f"{name}/{m}"])
                entry[m] |= {"gain_in_the_frozen_run": round(float((theirs - np.array(saved[f"frozen/{m}"])).mean()), 4)}
                if "random" not in name:  # the random questions are drawn differently here
                    entry[m] |= {"questions_that_differ": int((np.abs(theirs - got[name][:, j]) > 1e-3).sum())}
        out["gain"][name] = entry
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    out_path = RUNS / f"{args.run_id}.json"
    if out_path.exists():
        raise FileExistsError(f"Frozen output exists: {out_path}. Choose a new --run-id.")
    started = time.time()
    rehearsal, removed, before = (json.loads((RUNS / f"{name}.json").read_text(encoding="utf-8")) for name in ("demand_rehearsal_v2", "same_section_removed_v1", "answered_before_v1"))
    results = {"primary": primary(rehearsal)}
    print(json.dumps(results["primary"], indent=1))
    results["articles"] = articles(rehearsal)
    print(json.dumps(results["articles"], indent=1))
    d = bsard()
    results["removal_bsard"] = {}
    for label, settings, key in (("chosen settings", tuple(before["results"]["bsard"]["settings_per_split"][0]), "bsard"), ("default settings", (0.1, 0.3, 0.4), "bsard, default settings")):
        r = results["removal_bsard"][label] = removal(d, settings, removed["per_query"][key])
        print(f"BSARD, {label} {r['settings']}: {r['test_questions_with_a_shared_section']} questions, frozen Hit@10 {r['frozen_hit10']}")
        for name, entry in r["gain"].items():
            print(f"   {name:58s}" + "  ".join(f"{m} {e['mean']:+.4f} {e['ci95_percentile']} (108: {e.get('gain_in_the_frozen_run')}, differing questions {e.get('questions_that_differ')})" for m, e in entry.items()), flush=True)
    out_path.write_text(json.dumps({
        "run_id": args.run_id, "script": "scripts/111_independent_recompute.py", "status": "check of frozen runs, no new claim",
        "independent_of": "src/dhara and every other script; settings are read from the frozen runs",
        "reads": ["demand_rehearsal_v2", "same_section_removed_v1", "answered_before_v1"],
        "interval": "scipy bootstrap over articles or questions, 20,000 samples, percentile and BCa", "random_draws": RANDOM_DRAWS,
        "results": results, "seconds": round(time.time() - started),
    }, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    print(f"wrote {out_path} after {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
