"""Can a few hundred answered questions adapt a frozen retriever, and where does that stop working?

    python scripts/100_answered_question_adapter.py --run-id <new_id>     # ~3 min on 12 threads

Everything uses the frozen zero-shot index and cached query vectors; no encoder runs.
Scores are EXPLORATORY: the 480 questions were scored many times before this script.

Systems

    zero_shot          frozen BGE-M3
    question_blind     a fixed list: sections by how many training questions they answered
    popularity_only    frozen BGE-M3 plus a bonus for sections that answered many questions
    nearest_questions  the most similar answered questions vote for their sections
    move_only          first step of src/dhara/adapter.py: move the question
    votes_only         second step alone: votes of similar questions, question not moved
    adapter            both steps
    linear_popularity  the first version of the adapter: linear similarity plus the popularity
                       bonus. Kept because its failure on new topics led to the present one

What each block answers

    systems     nested 5-fold cross-validation by source case. Every setting is chosen
                inside the training folds
    controls    answers shuffled among the training questions; seven other random splits
    curve       how many answered questions are needed
    transfer    train on one newspaper, test on another
    limits      no training question may share a section (or an Act) with the test question
    labels      the same predictions scored on sections that advocates printed themselves
    wording     tested on the private original wording instead of the released paraphrase
    articles    tested on advocate articles that never supplied a question (development part only)
    synthetic   the same adapter trained on 3,627 synthetic questions
    encoders    the same comparison on four other frozen indexes
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")  # four blocks run side by side
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dhara.adapter import AnsweredQuestionAdapter, answer_counts, question_blind_scores, unit  # noqa: E402
from dhara.provision_eval import METRICS, ProvisionIndex, cluster_interval, group_folds  # noqa: E402

INDEX = Path("models/index_bge_m3_acttitle_v1")
SYNTHETIC_VECTORS = Path("models/index_bge_m3_zeroshot_v1/train_v6_query")  # queries carry no template, so any index's cache fits
SYNTHETIC = Path("data/processed/train_retrieval_v6.jsonl")
CORPUS = Path("data/processed/corpus_v1.jsonl")
PROBES = Path("data/processed/probe_questions_v2.jsonl")
ADVOCATE = Path("data/processed/advocate_citations_v1.jsonl")
SYSTEMS = ("zero_shot", "question_blind", "popularity_only", "nearest_questions", "linear_popularity", "votes_only", "move_only", "adapter")
GRID = {"ridge": (0.1, 0.3, 1.0), "width": (0.2, 0.3, 0.4, 0.6), "vote": (0.0, 0.1, 0.2, 0.4, 0.8), "neighbours": (5, 10, 20),
        "linear_ridge": (0.3, 1.0, 3.0, 10.0), "popularity": (0.0, 0.01, 0.02, 0.04, 0.08, 0.16)}
FIXED = {"ridge": 0.1, "width": 0.3, "vote": 0.4}       # every block except `systems`
FIXED_LINEAR = {"ridge": 1.0, "popularity": 0.02}
DRAWS = 5  # training samples per point of the curve, and shuffles
REPORTED = ("hit10", "ndcg10", "recall10", "act_hit10", "act_precision5")


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


class Study:
    def __init__(self, index_dir: Path = INDEX) -> None:
        self.index_dir = index_dir
        self.index = ProvisionIndex.load(index_dir, CORPUS)
        self.target = self.index.centroids()
        self.n_provisions = len(self.index.names)
        self.probes = read_jsonl(PROBES)
        self.q = np.load(index_dir / "probe_query_v2.npy").astype(np.float32)
        self.gold = [self.index.rows(p["gold_provision_ids"]) for p in self.probes]
        self.case = np.array([p["qid"].rsplit("_", 1)[0] for p in self.probes])
        self.source = np.array([p["qid"][:4] for p in self.probes])
        self.n = len(self.probes)

    def adapt(self, train, queries, ridge=FIXED["ridge"], width=FIXED["width"], vote=FIXED["vote"], gold=None) -> tuple:
        """Moved question vectors, and the votes to add to their provision scores."""
        gold = self.gold if gold is None else gold
        adapter = AnsweredQuestionAdapter.fit(self.q[train], [gold[i] for i in train], self.target, ridge, width, vote)
        return adapter.transform(queries), adapter.votes(queries)

    def adapt_linear(self, train, queries, ridge=FIXED_LINEAR["ridge"], popularity=FIXED_LINEAR["popularity"]) -> tuple:
        """The first version: linear similarity, and the same bonus for common sections whatever the question."""
        gold = [self.gold[i] for i in train]
        adapter = AnsweredQuestionAdapter.fit(self.q[train], gold, self.target, ridge, width=None)
        return adapter.transform(queries), popularity * np.log1p(answer_counts(gold, self.n_provisions))

    def evaluate(self, adapted: tuple, gold) -> dict:
        return self.index.evaluate(adapted[0], gold, adapted[1])

    def crossval(self, folds, sample=None, shuffle=None, test_queries=None, gold=None, **settings) -> dict:
        """Out-of-fold metrics of the adapter with fixed settings. `sample(rows, fold)` picks training rows."""
        out = {m: np.zeros(self.n) for m in METRICS}
        test_queries = self.q if test_queries is None else test_queries
        gold = self.gold if gold is None else gold
        for k in range(folds.max() + 1):
            test, train = np.flatnonzero(folds == k), np.flatnonzero(folds != k)
            if sample:
                train = sample(train, k)
            labels = list(self.gold)
            if shuffle is not None:
                order = np.random.default_rng(100 * shuffle + k).permutation(train)
                for i, j in zip(train, order):
                    labels[i] = self.gold[j]
            merge(out, test, self.evaluate(self.adapt(train, test_queries[test], gold=labels, **settings), [gold[i] for i in test]))
        return out


def merge(total: dict, rows: np.ndarray, part: dict) -> None:
    for m in total:
        total[m][rows] = part[m]


def nested(s: Study, folds: np.ndarray) -> tuple[dict, list[dict]]:
    out = {name: {m: np.zeros(s.n) for m in (*METRICS, "rank")} for name in SYSTEMS}
    chosen = []
    for k in range(5):
        test, train = np.flatnonzero(folds == k), np.flatnonzero(folds != k)
        inner = group_folds(s.case[train], 4, seed=k + 1)
        value = defaultdict(list)  # (system, settings) -> nDCG@10 in each inner fold
        for h in range(4):
            fit, held = train[inner != h], train[inner == h]
            held_gold = [s.gold[i] for i in held]
            log_counts = np.log1p(answer_counts([s.gold[i] for i in fit], s.n_provisions))

            def score(system: str, queries: np.ndarray, bonuses: dict) -> None:
                for settings, part in s.index.evaluate_many(queries, held_gold, bonuses, with_acts=False).items():
                    value[system, settings].append(part["ndcg10"].mean())

            score("popularity_only", s.q[held], {(p,): p * log_counts for p in GRID["popularity"]})
            for ridge in GRID["linear_ridge"]:
                score("linear_popularity", s.adapt_linear(fit, s.q[held], ridge)[0], {(ridge, p): p * log_counts for p in GRID["popularity"]})
            all_votes = {}
            for ridge, width in product(GRID["ridge"], GRID["width"]):
                moved, (rows, votes) = s.adapt(fit, s.q[held], ridge, width, vote=1.0)
                bonuses = {(ridge, width, v): (rows, v * votes) for v in GRID["vote"]}
                score("adapter", moved, bonuses)
                all_votes |= bonuses
            score("votes_only", s.q[held], all_votes)
            for neighbours in GRID["neighbours"]:
                votes = vote(s, fit, s.q[held], neighbours)
                value["nearest_questions", (neighbours,)].append(vote_metrics(s, votes, held_gold)["ndcg10"].mean())
        value |= {("move_only", settings): v for (system, settings), v in value.items() if system == "adapter" and settings[2] == 0}
        mean = {key: np.mean(v) for key, v in value.items()}
        pick = {name: max((key[1] for key in mean if key[0] == name), key=lambda settings: mean[name, settings]) for name in SYSTEMS[2:]}
        chosen.append({name: list(settings) for name, settings in pick.items()})

        q, test_gold, train_gold = s.q[test], [s.gold[i] for i in test], [s.gold[i] for i in train]
        log_counts = np.log1p(answer_counts(train_gold, s.n_provisions))
        merge(out["zero_shot"], test, s.index.evaluate(q, test_gold))
        merge(out["question_blind"], test, s.index.evaluate(np.zeros_like(q), test_gold, question_blind_scores(train_gold, s.n_provisions)))
        merge(out["popularity_only"], test, s.index.evaluate(q, test_gold, pick["popularity_only"][0] * log_counts))
        merge(out["nearest_questions"], test, vote_metrics(s, vote(s, train, q, *pick["nearest_questions"]), test_gold))
        merge(out["linear_popularity"], test, s.evaluate(s.adapt_linear(train, q, *pick["linear_popularity"]), test_gold))
        merge(out["votes_only"], test, s.evaluate((q, s.adapt(train, q, *pick["votes_only"])[1]), test_gold))
        for name in ("move_only", "adapter"):
            merge(out[name], test, s.evaluate(s.adapt(train, q, *pick[name]), test_gold))
    return out, chosen


def vote(s: Study, train: np.ndarray, queries: np.ndarray, neighbours: int) -> np.ndarray:
    """Nearest answered questions vote for their sections, weighted by cosine; the document index breaks ties."""
    similarity = queries @ s.q[train].T
    votes = np.zeros((len(queries), s.n_provisions), dtype=np.float32)
    for row, sims in zip(votes, similarity):
        for j in np.argsort(-sims)[:neighbours]:
            row[s.gold[train[j]]] += sims[j]
    return votes + 1e-3 * s.index.scores(queries)


def vote_metrics(s: Study, votes: np.ndarray, gold: list) -> dict:
    out = {m: np.zeros(len(gold)) for m in METRICS} | {"rank": np.zeros(len(gold), dtype=int)}
    s.index.fill_metrics(out, votes, [np.unique(g) for g in gold], 0)
    return out


def excluded_training(s: Study, level: str) -> dict[str, dict]:
    """For each question, train only on other cases that share no section (or no Act) with it."""
    keys = [set(g.tolist()) if level == "section" else set(s.index.acts[g].tolist()) for g in s.gold]
    out = {name: {m: np.zeros(s.n) for m in METRICS} for name in ("move_only", "adapter", "linear_popularity")}
    for i in range(s.n):
        rows = np.array([j for j in range(s.n) if s.case[j] != s.case[i] and not keys[j] & keys[i]])
        q, gold = s.q[i: i + 1], [s.gold[i]]
        moved, votes = s.adapt(rows, q)
        parts = s.index.evaluate_many(moved, gold, {"move_only": 0.0, "adapter": votes}) | {"linear_popularity": s.evaluate(s.adapt_linear(rows, q), gold)}
        for name, part in parts.items():
            merge(out[name], np.array([i]), part)
    return out


def compare(scores: dict, base: dict, groups, mask=None) -> dict:
    mask = np.ones(len(groups), dtype=bool) if mask is None else mask
    groups = np.asarray(groups)[mask]
    return {"n": int(mask.sum())} | {m: {"value": cluster_interval(scores[m][..., mask], groups),
                                         "minus_baseline": cluster_interval(scores[m][..., mask] - base[m][mask], groups)} for m in REPORTED}


def macro(scores: dict, gold: list) -> float:
    """Hit@10 averaged over designated sections instead of questions, so rare sections count as much as common ones."""
    per = defaultdict(list)
    for hit, g in zip(scores["hit10"], gold):
        for p in g:
            per[int(p)].append(hit)
    return round(float(np.mean([np.mean(v) for v in per.values()])), 4)


def stack(runs: list[dict]) -> dict:
    """One row per training draw, so that intervals can resample the draws."""
    return {m: np.stack([r[m] for r in runs]) for m in METRICS}


def line(name: str, r: dict) -> None:
    h, d = r["hit10"]["value"], r["hit10"]["minus_baseline"]
    n, e = r["ndcg10"]["value"], r["ndcg10"]["minus_baseline"]
    print(f"{name:44s} n={r['n']:3d}  Hit@10 {h['mean']:.3f} ({d['mean']:+.3f} {d['ci95']})  nDCG@10 {n['mean']:.3f} ({e['mean']:+.3f} {e['ci95']})", flush=True)


def block_systems(s: Study) -> dict:
    systems, chosen = nested(s, group_folds(s.case))
    zero = systems["zero_shot"]
    results = {"systems": {name: compare(v, zero, s.case) for name, v in systems.items()}}
    results["adapter_minus"] = {name: compare(systems["adapter"], systems[name], s.case) for name in SYSTEMS[1:-1]}
    results["macro_hit10_over_sections"] = {name: macro(v, s.gold) for name, v in systems.items()}
    folds = group_folds(s.case)
    results["asked_in_the_training_folds"] = {}
    for level, keys in (("section", s.gold), ("act", [np.unique(s.index.acts[g]) for g in s.gold])):
        asked = [set(np.concatenate([keys[i] for i in np.flatnonzero(folds != k)]).tolist()) for k in range(5)]
        results["asked_in_the_training_folds"][level] = round(float(np.mean([bool(asked[folds[i]] & set(keys[i].tolist())) for i in range(s.n)])), 4)
    counts = answer_counts(s.gold, s.n_provisions)
    rare = np.array([counts[g].max() <= 5 for g in s.gold])
    head = set(np.argsort(-counts)[:3].tolist())
    for label, mask in (("rare_sections_at_most_5_questions", rare), ("without_three_most_common_sections", np.array([not head & set(g.tolist()) for g in s.gold]))):
        results[label] = {name: compare(v, zero, s.case, mask) for name, v in systems.items()}
    for name, r in results["systems"].items():
        line(name, r)
    for name, r in results["adapter_minus"].items():
        line(f"adapter minus {name}", r)
    return {"results": results, "chosen_per_fold": chosen, "per_query": [
        {"qid": p["qid"], "fold": int(folds[i]), **{name: {"rank": int(v["rank"][i]), **{m: round(float(v[m][i]), 4) for m in REPORTED}} for name, v in systems.items()}}
        for i, p in enumerate(s.probes)]}


def block_controls(s: Study) -> dict:
    zero, folds = s.index.evaluate(s.q, s.gold), group_folds(s.case)
    results = {"fixed_settings": compare(s.crossval(folds), zero, s.case), "controls": {
        "shuffled_answers": compare(stack([s.crossval(folds, shuffle=k) for k in range(1, DRAWS + 1)]), zero, s.case),
        "other_random_splits_hit10": [round(float(s.crossval(group_folds(s.case, seed=k))["hit10"].mean()), 4) for k in range(1, 8)]}}
    line("control: answers shuffled", results["controls"]["shuffled_answers"])
    print("control: other splits, Hit@10", results["controls"]["other_random_splits_hit10"], flush=True)
    results["curve"] = {}
    for size in (25, 50, 100, 200):
        runs = [s.crossval(folds, sample=lambda rows, k, d=draw: np.random.default_rng(10 * d + k).permutation(rows)[:size]) for draw in range(DRAWS)]
        results["curve"][str(size)] = compare(stack(runs), zero, s.case)
        line(f"trained on {size} answered questions", results["curve"][str(size)])
    results["transfer"] = {}
    for train, test in (("prot", "ajke"), ("ajke", "prot"), ("prot", "lawy")):
        mask = s.source == test
        part = s.evaluate(s.adapt(np.flatnonzero(s.source == train), s.q), s.gold)
        results["transfer"][f"{train}_to_{test}"] = compare(part, zero, s.case, mask)
        line(f"train {train}, test {test}", results["transfer"][f"{train}_to_{test}"])
    return {"results": results}


def block_limits(s: Study, level: str) -> dict:
    zero = s.index.evaluate(s.q, s.gold)
    parts = excluded_training(s, level)
    results = {f"no_shared_{level}": {name: compare(part, zero, s.case) for name, part in parts.items()}}
    for name, r in results[f"no_shared_{level}"].items():
        line(f"no shared {level} in training: {name}", r)
    return {"results": {"limits": results}}


def block_labels(s: Study) -> dict:
    """Sections that advocates printed, the original wording, and articles that never supplied a question."""
    zero, folds, results = s.index.evaluate(s.q, s.gold), group_folds(s.case), {}
    advocate = read_jsonl(ADVOCATE)
    cited = {}
    for kind in ("article", "reply"):  # a reply to the question itself overrides the article behind it
        for item in advocate:
            if item["kind"] == kind:
                for qid in item["qids"]:
                    cited[qid] = (kind, item["cited_provision_ids"])
    qids = [p["qid"] for p in s.probes]
    labels = [s.index.rows(cited[q][1]) if q in cited else s.gold[i] for i, q in enumerate(qids)]
    zero_cited, ours_cited = s.index.evaluate(s.q, labels), s.crossval(folds, gold=labels)
    blind_cited = {m: np.zeros(s.n) for m in METRICS}
    for k in range(5):
        test = np.flatnonzero(folds == k)
        prior = question_blind_scores([s.gold[i] for i in np.flatnonzero(folds != k)], s.n_provisions)
        merge(blind_cited, test, s.index.evaluate(np.zeros_like(s.q[test]), [labels[i] for i in test], prior))
    results["labels_printed_by_advocates"] = {}
    for name, mask in (("all", np.array([q in cited for q in qids])), ("reply_to_the_question", np.array([cited.get(q, ("",))[0] == "reply" for q in qids]))):
        results["labels_printed_by_advocates"][name] = {
            "adapter": compare(ours_cited, zero_cited, s.case, mask), "question_blind": compare(blind_cited, zero_cited, s.case, mask),
            "our_label_shares_a_section": round(float(np.mean([bool(set(labels[i].tolist()) & set(s.gold[i].tolist())) for i in np.flatnonzero(mask)])), 4)}
        line(f"advocate labels ({name})", results["labels_printed_by_advocates"][name]["adapter"])
        line("   question-blind", results["labels_printed_by_advocates"][name]["question_blind"])

    if not (INDEX / "verbatim_query.npy").exists():
        raise SystemExit("private vectors missing: run scripts/99_build_advocate_citation_set.py --encode first")
    verbatim = np.load(INDEX / "verbatim_query.npy")
    assert json.loads((INDEX / "verbatim_query.json").read_text(encoding="utf-8")) == qids
    zero_verbatim = s.index.evaluate(verbatim, s.gold)
    results["wording"] = {"zero_shot_original_minus_paraphrase": compare(zero_verbatim, zero, s.case),
                          "trained_on_paraphrase_tested_on_original": compare(s.crossval(folds, test_queries=verbatim), zero_verbatim, s.case)}
    line("trained on paraphrase, tested on original", results["wording"]["trained_on_paraphrase_tested_on_original"])

    items = {item["item_id"]: item for item in advocate if item["kind"] == "article" and item["part"] == "development"}
    everything, blind = np.arange(s.n), question_blind_scores(s.gold, s.n_provisions)
    results["articles_development"], per_article = {}, []
    for view in ("advocate_title", "advocate_title_opening"):
        ids = json.loads((INDEX / f"{view}_query.json").read_text(encoding="utf-8"))
        rows = [i for i, name in enumerate(ids) if name in items]  # reserved articles are never read past this line
        vectors, urls = np.load(INDEX / f"{view}_query.npy")[rows], [items[ids[i]]["source_url"] for i in rows]
        labels = [s.index.rows(items[ids[i]]["cited_provision_ids"]) for i in rows]
        base = s.index.evaluate(vectors, labels)
        systems = {"adapter": s.evaluate(s.adapt(everything, vectors), labels), "linear_popularity": s.evaluate(s.adapt_linear(everything, vectors), labels),
                   "question_blind": s.index.evaluate(np.zeros_like(vectors), labels, blind)}
        few = np.array([len(g) <= 3 for g in labels])
        results["articles_development"][view] = {name: compare(v, base, urls) for name, v in systems.items()} | {
            "adapter_one_to_three_sections": compare(systems["adapter"], base, urls, few)}
        for name, r in results["articles_development"][view].items():
            line(f"unseen articles, {view[9:]}: {name}"[:60], r)
        per_article += [{"item_id": ids[i], "view": view, "zero_shot_rank": int(base["rank"][j]), **{f"{n}_rank": int(v["rank"][j]) for n, v in systems.items()}} for j, i in enumerate(rows)]
    return {"results": results, "per_article_development": per_article}


def block_synthetic(s: Study) -> dict:
    zero = s.index.evaluate(s.q, s.gold)
    counts = answer_counts(s.gold, s.n_provisions)
    rows = read_jsonl(SYNTHETIC)
    texts = sorted({r["question"] for r in rows})
    if hashlib.sha1("\n".join(texts).encode("utf-8")).hexdigest() != SYNTHETIC_VECTORS.with_suffix(".fingerprint").read_text(encoding="utf-8").strip():
        raise ValueError(f"{SYNTHETIC_VECTORS}.npy does not match {SYNTHETIC}")
    vectors = unit(np.load(SYNTHETIC_VECTORS.with_suffix(".npy")).astype(np.float32))
    at = {t: i for i, t in enumerate(texts)}
    provision_of = {c["chunk_id"]: c["provision_id"] for c in read_jsonl(CORPUS)}
    real = {p["qid"] for p in s.probes} | {p["question_bn"] for p in s.probes}  # the pool also holds 408 of the 480 real questions
    synthetic = [(at[r["question"]], s.index.rows(sorted({provision_of[c] for c in r["positive_chunk_ids"] if provision_of.get(c) in s.index.position})))
                 for r in rows if r["qid"] not in real and r["question"] not in real]
    synthetic = [(i, g) for i, g in synthetic if len(g)]
    results = {"questions": len(synthetic), "on_sections_citizens_asked_about": sum(bool(counts[g].any()) for _, g in synthetic)}
    adapter = AnsweredQuestionAdapter.fit(vectors[[i for i, _ in synthetic]], [g for _, g in synthetic], s.target, **FIXED)
    moved = adapter.transform(s.q)
    for name, bonus in (("move_only", 0.0), ("adapter", adapter.votes(s.q))):
        results[name] = compare(s.index.evaluate(moved, s.gold, bonus), zero, s.case)
        line(f"trained on {len(synthetic)} synthetic, {name}", results[name])
    return {"results": {"synthetic": results}}


def block_encoders(index_dir: str) -> dict:
    """The same out-of-fold comparison on another frozen index: other document templates, fine-tuned encoders."""
    s = Study(Path(index_dir))
    zero = s.index.evaluate(s.q, s.gold)
    folds = group_folds(s.case)
    adapted = s.crossval(folds)
    result = compare(adapted, zero, s.case)
    line(f"on {Path(index_dir).name}", result)
    return {"results": {"other_encoders": {Path(index_dir).name: result | OTHER_INDEXES[index_dir]}}}


def other_index(index_dir: Path, out_path: Path) -> None:
    """Zero-shot and adapter on a new encoder, written as its own run."""
    s = Study(index_dir)
    folds, zero = group_folds(s.case), s.index.evaluate(s.q, s.gold)
    scores = {"zero_shot": zero, "move_only": s.crossval(folds, vote=0.0), "adapter": s.crossval(folds)}
    results = {name: compare(v, zero, s.case) for name, v in scores.items()}
    for name, r in results.items():
        line(f"{index_dir.name}: {name}", r)
    out_path.write_text(json.dumps({
        "run_id": out_path.stem, "script": "scripts/100_answered_question_adapter.py --index", "status": "exploratory", "index": index_dir.as_posix(),
        "manifest": json.loads((index_dir / "manifest.json").read_text(encoding="utf-8")), "fixed_settings": FIXED, "results": results,
        "per_query": [{"qid": p["qid"], **{name: {m: round(float(v[m][i]), 4) for m in REPORTED} for name, v in scores.items()}} for i, p in enumerate(s.probes)],
    }, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    print(f"wrote {out_path}")


OTHER_INDEXES = {
    "models/index_bge_m3_zeroshot_v1": {"encoder": "BGE-M3, not trained", "document_text": "section title and text"},
    "models/index_bge_m3_zeroshot_v6tpl": {"encoder": "BGE-M3, not trained", "document_text": "Act title, section number and text"},
    "models/index_bge_m3_attempt4_v1": {"encoder": "BGE-M3 fine-tuned on synthetic questions only", "document_text": "Act title, section title and text"},
    "models/index_bge_m3_finetuned_v6": {"encoder": "v6, the served model", "document_text": "Act title, section number and text",
                                         "warning": "408 of the 480 questions were in the training data of this encoder, so its own score is too high"},
}
BLOCKS = {"systems": (block_systems, ()), "controls": (block_controls, ()), "section": (block_limits, ("section",)), "act": (block_limits, ("act",)),
          "labels": (block_labels, ()), "synthetic": (block_synthetic, ())}


def run_block(name: str) -> dict:
    if name in OTHER_INDEXES:
        return block_encoders(name)
    block, args = BLOCKS[name]
    return block(Study(), *args)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--workers", type=int, default=4, help="parallel blocks; each needs about 0.6 GB")
    parser.add_argument("--index", type=Path, help="compare only on this other index (scripts/77 builds one), with fixed settings")
    args = parser.parse_args()
    out_path = Path("results/runs") / f"{args.run_id}.json"
    if out_path.exists():
        raise FileExistsError(f"Frozen output exists: {out_path}. Choose a new --run-id.")
    started = time.time()
    if args.index:
        other_index(args.index, out_path)
        return
    with ProcessPoolExecutor(args.workers) as pool:
        names = [*BLOCKS, *OTHER_INDEXES]
        parts = dict(zip(names, pool.map(run_block, names)))
    results: dict = {}
    for part in parts.values():
        for key, value in part["results"].items():
            results[key] = {**results.get(key, {}), **value}
    probes = read_jsonl(PROBES)
    out_path.write_text(json.dumps({
        "run_id": args.run_id, "script": "scripts/100_answered_question_adapter.py", "status": "exploratory",
        "why_exploratory": "The 480 questions were scored many times before; reserved advocate articles were not read.",
        "index": INDEX.as_posix(), "questions": len(probes), "source_cases": len({p["qid"].rsplit("_", 1)[0] for p in probes}),
        "per_source": dict(Counter(p["qid"][:4] for p in probes)),
        "split": "5 folds grouped by source case, seed 0; settings chosen by 4 inner folds on nDCG@10",
        "grid": GRID, "order_of_chosen_settings": {"adapter, move_only, votes_only": "ridge, width, vote", "linear_popularity": "ridge, popularity"}, "chosen_per_fold": parts["systems"]["chosen_per_fold"],
        "fixed_settings_elsewhere": {"adapter": FIXED, "linear_popularity": FIXED_LINEAR},
        "interval": "95% percentile bootstrap, 10,000 samples, over source cases, and over the 5 training draws for `curve` and `shuffled_answers`; minus_baseline is paired against zero-shot unless the name says otherwise",
        "results": results, "per_query": parts["systems"]["per_query"], "per_article_development": parts["labels"]["per_article_development"],
        "seconds": round(time.time() - started),
    }, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    print(f"wrote {out_path} after {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
