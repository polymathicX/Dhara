"""Try to break the method of the demand study, one point at a time.

    python scripts/112_audit_demand_method.py --run-id method_audit_sifat_v1      # ~20 min on 8 threads

    folds       do folds ever separate two questions of one source case or one article, and which
                texts occur on both sides of a split?
    settings    black-box leak test: replace the vectors and the labels of the test fold by noise and
                choose the settings again. If a choice moves, it had looked at the test fold
    pairs       the two-by-two experiment: number of pairs in each cell, fold by fold and draw by draw,
                and how many different questions stand behind them
    distinct    ILSIC again with every question used at most once in every cell, because `pairs` shows
                that some cells of scripts/101 repeat their questions and others do not
    copies      what is left in training after scripts/109 says the close questions are gone, seen with
                two measures that it does not use, and the gain without those as well
    interval    how often `cluster_interval` covers a known truth, with uneven groups and few training draws
    metrics     average precision cut at 100, as in the first BSARD paper, and all ranks again with every
                place given out once. Sections with equal scores share a place in the project's count

Exploratory data only. The reserved advocate articles are not read: only the public labels of the
development and legacy parts are used, and no reserved vector is loaded.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dhara.adapter import AnsweredQuestionAdapter, median_distance, similarity, unit  # noqa: E402
from dhara.normalize import light  # noqa: E402
from dhara.provision_eval import cluster_interval, group_folds  # noqa: E402

RUNS = Path("results/runs")
BENCHMARKS = ("dhara", "ilsic", "stard", "bsard")


def import_script(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def collection(name: str) -> tuple[dict, list[str]]:
    """Data of scripts/103 and the question texts in the same order."""
    shared, control, close = (import_script(n, f) for n, f in (("answered_before", "103_answered_before.py"), ("question_blind", "98_question_blind_control.py"), ("closeness", "109_close_questions_removed.py")))
    splits = control.load()
    return shared.load(name, splits, shared.vector_dir(shared.MODEL)), close.question_texts(name, shared, splits)


# ---------------------------------------------------------------- folds

def check_folds() -> dict:
    study = import_script("adapter_study", "100_answered_question_adapter.py")
    close = import_script("closeness", "109_close_questions_removed.py")
    probes = study.read_jsonl(study.PROBES)
    case = np.array([p["qid"].rsplit("_", 1)[0] for p in probes])
    split_cases = {}
    for seed in range(8):
        fold = group_folds(case, seed=seed)
        split_cases[f"5 folds, seed {seed}"] = sum(len(set(fold[case == c])) > 1 for c in set(case))
    outer = group_folds(case)
    for k in range(5):
        inside = case[outer != k]
        inner = group_folds(inside, 4, seed=k + 1)
        split_cases[f"inner folds of outer fold {k}"] = sum(len(set(inner[inside == c])) > 1 for c in set(inside))

    # A case is a qid prefix. The advocate file knows the article address of some questions, which tests that assumption.
    row = {p["qid"]: i for i, p in enumerate(probes)}
    known = [r for r in study.read_jsonl(study.ADVOCATE) if r["part"] != "reserved" and r["qids"]]
    several = []
    for r in known:
        rows = [row[q] for q in r["qids"] if q in row]
        if len({case[i] for i in rows}) > 1:
            several.append({"source_url": r["source_url"], "qids": [probes[i]["qid"] for i in rows], "folds": [int(outer[i]) for i in rows]})
    out = {"cases": len(set(case)), "cases_split_between_folds": split_cases,
           "articles_with_a_known_address": len(known), "articles_whose_questions_have_several_case_names": several, "same_text_on_both_sides": {}, "dhara_pairs_in_different_folds": {}}

    overlap = close.text_overlap([p["question_bn"] for p in probes], [p["question_bn"] for p in probes])
    a, b = np.triu_indices(len(probes), 1)
    for cut in (0.5, 0.3, 0.2):
        near = overlap[a, b] >= cut
        out["dhara_pairs_in_different_folds"][f"text overlap {cut} or more"] = {
            "all_pairs": int(near.sum()), "same_case": int((near & (case[a] == case[b])).sum()),
            "different_cases_in_different_folds": int((near & (outer[a] != outer[b])).sum()),
            "examples": [[probes[i]["qid"], probes[j]["qid"], round(float(overlap[i, j]), 3)] for i, j in zip(a[near & (outer[a] != outer[b])], b[near & (outer[a] != outer[b])])][:12]}
    for name in BENCHMARKS:
        d, texts = collection(name)
        plain = [" ".join(light(t).lower().split()) for t in texts]
        tested = shared = 0
        for train, test in d["splits"]:
            there = {plain[i] for i in train}
            tested, shared = tested + len(test), shared + sum(plain[i] in there for i in test)
        out["same_text_on_both_sides"][name] = {"test_questions": tested, "with_an_identical_training_question": shared}
    return out


# ---------------------------------------------------------------- settings

def noisy(vectors: np.ndarray, gold: list, rows: np.ndarray, sections: int, seed: int = 0) -> tuple[np.ndarray, list]:
    """The same data with random unit vectors and random labels in `rows`."""
    rng = np.random.default_rng(seed)
    vectors, gold = vectors.copy(), list(gold)
    vectors[rows] = unit(rng.normal(size=(len(rows), vectors.shape[1]))).astype(vectors.dtype)
    for i in rows:
        gold[i] = rng.choice(sections, size=len(gold[i]), replace=False)
    return vectors, gold


def nested_choice(k: int) -> list:
    """Settings that scripts/100 chooses for outer fold k when fold k holds noise."""
    study = import_script("adapter_study", "100_answered_question_adapter.py")
    s = study.Study()
    folds = group_folds(s.case)
    s.q, s.gold = noisy(s.q, s.gold, np.flatnonzero(folds == k), s.n_provisions)
    return study.nested(s, folds)[1][k]


def shared_choice(job: tuple[str, int]) -> dict:
    """Settings of scripts/103 and 107 for one split, with real and with replaced test questions."""
    name, k = job
    shared = import_script("answered_before", "103_answered_before.py")
    d, _ = collection(name)
    target, (train, test) = d["index"].centroids(), d["splits"][k]
    real = [list(shared.choose(d, target, train)), shared.choose_neighbours(d, train)]
    d["q"], d["gold"] = noisy(d["q"], d["gold"], test, len(d["index"].names))
    return {"collection": name, "split": k, "real": real, "test_part_replaced": [list(shared.choose(d, target, train)), shared.choose_neighbours(d, train)]}


def two_by_two_choice(k: int) -> dict:
    """Settings of scripts/101 for test fold k of Dhara, with real and with replaced test questions."""
    wording = import_script("wording_or_demand", "101_wording_or_demand.py")
    d, target = wording.dhara_data(wording.SYNTHETIC, "cpu")
    v, size = (k + 1) % 5, d.flat_size()
    held = np.flatnonzero(d.folds == v)

    def choose() -> dict:
        out = {}
        for demand in d.DEMANDS:
            runs = []
            for draw in range(wording.DRAWS_FOR_SETTINGS):
                sections, chosen = d.draw(demand, draw, (k, v), size)
                runs.append({w: wording.train_and_score(d.index, target, side.vectors[rows], [[g] for g in sections], d.queries[held], [d.gold[i] for i in held]) for w, (side, rows) in chosen.items()})
            out[demand] = {w: list(wording.best([r[w] for r in runs])) for w in ("citizen", "synthetic")}
        return out

    real = choose()
    d.queries, d.gold = noisy(d.queries, d.gold, np.flatnonzero(d.folds == k), len(d.index.names))
    d.citizen = wording.Side(d.queries, [np.asarray(g).tolist() for g in d.gold])
    return {"fold": k, "real": real, "test_part_replaced": choose()}


def check_settings(pool, adapter_run: str) -> dict:
    frozen = json.loads((RUNS / f"{adapter_run}.json").read_text(encoding="utf-8"))["chosen_per_fold"]
    jobs = [("bsard", 0), ("ilsic", 0), *(("dhara", k) for k in range(5)), ("stard", 0), ("stard", 3)]
    nested, shared, cells = pool.map(nested_choice, range(5)), pool.map(shared_choice, jobs), pool.map(two_by_two_choice, range(5))
    nested, shared, cells = [json.loads(json.dumps(x)) for x in nested], list(shared), list(cells)
    return {"scripts/100, nested folds": {"folds": 5, "choices_that_moved": sum(a != b for a, b in zip(nested, frozen)), "test_part_replaced": nested, "real": frozen},
            "scripts/103 and 107": {"splits": len(shared), "choices_that_moved": sum(r["real"] != r["test_part_replaced"] for r in shared), "rows": shared},
            "scripts/101, Dhara": {"folds": 5, "choices_that_moved": sum(r["real"] != r["test_part_replaced"] for r in cells), "rows": cells}}


# ---------------------------------------------------------------- pairs

def check_pairs() -> dict:
    wording = import_script("wording_or_demand", "101_wording_or_demand.py")
    d, _ = wording.dhara_data(wording.SYNTHETIC, "cpu")
    size, out = d.flat_size(), {}
    cells = defaultdict(lambda: {"pairs": [], "different_questions": [], "different_sections": []})
    for demand in d.DEMANDS:
        for k in range(5):
            for draw in range(wording.DRAWS):
                sections, chosen = d.draw(demand, draw, (k,), size)
                for w, (_, rows) in chosen.items():
                    c = cells[f"{demand} / {w}"]
                    c["pairs"].append(len(rows)), c["different_questions"].append(len(set(rows))), c["different_sections"].append(len(set(sections)))
    out["dhara"] = {name: {key: {"mean": round(float(np.mean(v)), 1), "smallest": min(v), "largest": max(v)} for key, v in c.items()} for name, c in cells.items()}
    once, same = (np.array(cells[f"{x} / citizen"]["pairs"]).reshape(5, -1) for x in d.DEMANDS[:2])
    out["dhara_pairs_per_fold"] = {"each asked section once": once.mean(axis=1).round(1).tolist(), "natural, same size": same.mean(axis=1).round(1).tolist()}
    cells = defaultdict(lambda: {"pairs": [], "different_questions": [], "different_sections": []})
    data = wording.ilsic_data()
    held = set(data["held"])
    citizen, synthetic = wording.Side(data["vectors"]["train"], [[] if i in held else g for i, g in enumerate(data["train"])]), data["synthetic"]
    for size in (400, 2000):
        for draw in range(wording.DRAWS):
            for demand, (a, pool, b) in {"natural": (citizen, data["pool"], synthetic), "court cases": (synthetic, np.arange(wording.SYNTHETIC_SAMPLE), citizen)}.items():
                rng = np.random.default_rng([draw, size])  # as in ilsic_cell
                kept, sections = wording.pairs_from(a, pool, b, rng, size)
                other = b.least_used(sections, rng)
                for w, rows in zip(("citizen", "synthetic") if demand == "natural" else ("synthetic", "citizen"), (kept, other)):
                    c = cells[f"{demand}, {size} / {w}"]
                    c["pairs"].append(len(rows)), c["different_questions"].append(len(set(rows))), c["different_sections"].append(len(set(sections)))
    out["ilsic"] = {name: {key: {"mean": round(float(np.mean(v)), 1), "smallest": min(v), "largest": max(v)} for key, v in c.items()} for name, c in cells.items()}
    return out


# ---------------------------------------------------------------- distinct

DISTINCT_SIZES = (400, 900)


def distinct_pairs(first, pool, second, rng, size: int) -> tuple[list[int], list[int], list[int]]:
    """Rows of `first`, their sections, and rows of `second`, with no question used twice on either side.

    Like `pairs_from`, except that a section is only open while `second` still has an unused question for it."""
    unused = {g: rng.permutation(rows).tolist() for g, rows in second.by_section.items()}
    used, kept, sections, others = set(), [], [], []
    for row in rng.permutation(pool):
        options = []
        for g in map(int, first.labels[row]):
            while unused.get(g) and unused[g][-1] in used:
                unused[g].pop()
            if unused.get(g):
                options.append(g)
        if options:
            g = int(rng.choice(options))
            other = unused[g].pop()
            used.add(other)
            kept.append(int(row)), sections.append(g), others.append(int(other))
        if len(kept) == size:
            break
    return kept, sections, others


def distinct_cell(demand: str, size: int, draw: int) -> dict:
    """Both wordings of one training set without repeated questions, at every setting, as `ilsic_cell` of scripts/101."""
    wording = import_script("wording_or_demand", "101_wording_or_demand.py")
    d = wording.ilsic_data()
    rng, held = np.random.default_rng([draw, size, 7]), set(d["held"])
    citizen, synthetic = wording.Side(d["vectors"]["train"], [[] if i in held else g for i, g in enumerate(d["train"])]), d["synthetic"]
    if demand == "natural":
        rows, sections, others = distinct_pairs(citizen, d["pool"], synthetic, rng, size)
        chosen = {"citizen": (citizen, rows), "synthetic": (synthetic, others)}
    else:
        rows, sections, others = distinct_pairs(synthetic, np.arange(wording.SYNTHETIC_SAMPLE), citizen, rng, size)
        chosen = {"synthetic": (synthetic, rows), "citizen": (citizen, others)}
    queries, n = np.concatenate([d["vectors"]["test"], d["vectors"]["train"][d["held"]]]), len(d["gold"])
    out = {"pairs": len(sections), "sections": len(set(sections)), "different_questions": {w: len(set(r)) for w, (_, r) in chosen.items()}}
    for w, (side, picked) in chosen.items():
        scores = wording.train_and_score(d["index"], d["target"], side.vectors[picked], [[g] for g in sections], queries, d["gold"] + [d["train"][i] for i in d["held"]])
        out[w] = {"test": {s: {m: x[:n] for m, x in part.items()} for s, part in scores.items()}, "validation": {s: {m: x[n:] for m, x in part.items()} for s, part in scores.items()}}
    return out


def check_distinct(pool) -> dict:
    wording = import_script("wording_or_demand", "101_wording_or_demand.py")
    groups = list(range(len(wording.ilsic_data()["gold"])))
    jobs = [(demand, size, draw) for size in DISTINCT_SIZES for demand in ("court cases", "natural") for draw in range(wording.DRAWS)]
    parts = dict(zip(jobs, pool.map(distinct_cell, *zip(*jobs))))
    cells, grids, sizes = {}, {}, {}
    for size in DISTINCT_SIZES:
        for demand in ("court cases", "natural"):
            key, runs = (f"{demand}, {size}", size), [parts[demand, size, draw] for draw in range(wording.DRAWS)]
            sizes[key[0]] = {"pairs": sorted({r["pairs"] for r in runs}), "different_questions": {w: sorted({r["different_questions"][w] for r in runs}) for w in ("citizen", "synthetic")},
                             "different_sections_mean": round(float(np.mean([r["sections"] for r in runs])), 1)}
            grids[key] = {w: [r[w]["test"] for r in runs] for w in ("citizen", "synthetic")}
            cells[key] = {w: wording.with_variants(grids[key][w], [wording.best([r[w]["validation"] for r in runs[: wording.DRAWS_FOR_SETTINGS]])] * wording.DRAWS) for w in grids[key]}
    pairs = [((f"natural, {n}", n), (f"court cases, {n}", n)) for n in DISTINCT_SIZES]
    effects = wording.factorial(cells, pairs, groups)
    grid = wording.at_every_setting(grids, pairs, groups)
    keep = ("demand", "wording", "demand_minus_wording", "wording_under_natural_demand", "wording_under_other_demand")
    return {"sizes": sizes, "effects_hit10": {name: {e: {k: v for k, v in entry["hit10"][e].items() if k != "by_draw"} for e in keep} for name, entry in effects.items()},
            "range_over_24_settings_hit10": {name: {e: [min(x["hit10"][e]["mean"] for x in table.values()), max(x["hit10"][e]["mean"] for x in table.values())] for e in keep[:3]} for name, table in grid.items()}}


# ---------------------------------------------------------------- copies

def containment(new: list[str], old: list[str], n: int = 5) -> np.ndarray:
    """Shared character n-grams divided by those of the SHORTER text. The Jaccard index of scripts/109 stays
    low when a short question is repeated inside a longer one; this does not."""
    from sklearn.feature_extraction.text import CountVectorizer

    grams = CountVectorizer(analyzer="char", ngram_range=(n, n), binary=True, dtype=np.float32).fit_transform([light(t).lower() for t in new + old])
    a, b = grams[: len(new)], grams[len(new):]
    return np.asarray((a @ b.T).todense()) / np.maximum(np.minimum(np.asarray(a.sum(axis=1)), np.asarray(b.sum(axis=1)).T), 1)


def check_copies(name: str) -> dict:
    close, removal = import_script("closeness", "109_close_questions_removed.py"), import_script("removal", "108_same_section_removed.py")
    d, texts = collection(name)
    chosen = json.loads((RUNS / "answered_before_v1.json").read_text(encoding="utf-8"))["results"][name]["settings_per_split"]
    q, index, target = d["q"].astype(np.float64), d["index"], d["index"].centroids()
    conditions = ("all", "overlap_0.2", "closest_5", "containment_0.5", "containment_0.4", "containment_0.4 or cosine rank 5", "containment_0.3")
    hits, removed = {c: {} for c in ("frozen", *conditions)}, {c: {} for c in conditions}
    left = {c: [] for c in ("overlap_0.2", "closest_5")}
    for (train, test), (ridge, width, vote) in zip(d["splits"], chosen):
        gold = [d["gold"][t] for t in test]
        answered = np.unique(np.concatenate([d["gold"][i] for i in train]))
        answers = np.stack([np.isin(answered, d["gold"][i]) for i in train]).astype(np.float64)
        moves = unit(np.stack([target[d["gold"][i]].astype(np.float64).mean(axis=0) for i in train])) - q[train]
        scale = width * median_distance(q[train])
        inverse = np.linalg.inv(similarity(q[train], q[train], scale) + ridge * np.eye(len(train)))
        k, cosine = similarity(q[test], q[train], scale), q[test] @ q[train].T
        inside = containment([texts[t] for t in test], [texts[i] for i in train])
        gone = close.to_remove(close.text_overlap([texts[t] for t in test], [texts[i] for i in train]), cosine)
        gone = {c: gone[c] for c in ("all", "overlap_0.2", "closest_5")} | {f"containment_{x}": inside >= x for x in (0.5, 0.4, 0.3)}
        gone["containment_0.4 or cosine rank 5"] = gone["containment_0.4"] | gone["closest_5"]
        for c in left:
            rest = np.where(gone[c], -1, inside)
            best = rest.argmax(axis=1)
            left[c] += [(float(rest[i, j]), float(cosine[i, j]), int(test[i]), int(train[j])) for i, j in enumerate(best)]
        hits["frozen"] |= dict(zip(test, index.evaluate(q[test], gold)["hit10"]))
        full = k @ inverse
        for c in conditions:
            a = full.copy()
            for i in np.flatnonzero(gone[c].any(axis=1)):
                a[i] = removal.weights_without(inverse, k[i], np.flatnonzero(gone[c][i]))
            part = index.evaluate(unit(q[test] + a @ moves), gold, (answered, vote * np.maximum(0, a @ answers).astype(np.float32)))
            hits[c] |= dict(zip(test, part["hit10"]))
            removed[c] |= dict(zip(test, gone[c].sum(axis=1)))
    tested = sorted(hits["frozen"])
    groups = [d["groups"][i] for i in tested]
    frozen = np.array([hits["frozen"][i] for i in tested])
    out = {"test_questions": len(tested), "gain_hit10": {}, "left_in_training": {}}
    for c in conditions:
        n = np.array([removed[c][i] for i in tested])
        out["gain_hit10"][c] = cluster_interval(np.array([hits[c][i] for i in tested]) - frozen, groups) | {"share_affected": round(float((n > 0).mean()), 4), "removed_on_average": round(float(n.mean()), 2)}
    for c, rows in left.items():
        rows = sorted(rows, reverse=True)
        out["left_in_training"][f"after {c}"] = {f"test_questions_with_containment_{x}_or_more": sum(r[0] >= x for r in rows) for x in (0.8, 0.5, 0.4)} | {
            "closest_pairs": [{"containment": round(r[0], 3), "cosine": round(r[1], 3), "test": d["ids"][r[2]], "training": d["ids"][r[3]],
                               "share_a_section": bool(set(d["gold"][r[2]].tolist()) & set(d["gold"][r[3]].tolist()))} for r in rows[:15]]}
    return out


# ---------------------------------------------------------------- interval

def check_interval(simulations: int = 1000, draws: int = 2000) -> dict:
    """Coverage of the 95% interval for paired differences with a known mean."""
    study = import_script("adapter_study", "100_answered_question_adapter.py")
    case = [p["qid"].rsplit("_", 1)[0] for p in study.read_jsonl(study.PROBES)]
    sizes = sorted(Counter(case).values(), reverse=True)
    wording = json.loads((RUNS / "wording_or_demand_v3.json").read_text(encoding="utf-8"))["results"]
    seen = {f"{data}, {c}, {e}": round(float(np.std(wording[data]["effects"][f"{c}/tuned"]["hit10"][e]["by_draw"], ddof=1)), 4)
            for data, c in (("dhara", "natural, same size vs each asked section once"), ("ilsic", "natural, 400 vs court cases, 400")) for e in ("demand", "wording")}
    rng = np.random.default_rng(0)
    out = {"questions_per_case": {"cases": len(sizes), "largest": sizes[:5], "median": float(np.median(sizes))}, "spread_between_training_draws_in_the_real_runs": seen, "coverage": {}}
    designs = {
        "one question per group, 95": ([1] * 95, 1, 0.0), "real case sizes": (sizes, 1, 0.0), "real case sizes, one case of 40 more": (sizes + [40], 1, 0.0),
        "real case sizes, 10 training draws": (sizes, 10, 0.013), "real case sizes, 5 training draws": (sizes, 5, 0.013), "real case sizes, 3 training draws": (sizes, 3, 0.013),
        "real case sizes, 3 training draws that differ much": (sizes, 3, 0.04), "real case sizes, 10 training draws that differ much": (sizes, 10, 0.04),
    }
    for name, (group_sizes, runs, spread) in designs.items():
        groups, truth, covered, widths, naive = np.repeat(np.arange(len(group_sizes)), group_sizes), 0.1, 0, [], 0
        for _ in range(simulations):
            own = rng.normal(0, 0.35, len(group_sizes))[groups] + rng.normal(0, 0.35, len(groups))
            values = truth + own + rng.normal(0, spread, (runs, 1)) + rng.normal(0, 0.2, (runs, len(groups))) * (runs > 1)
            low, high = cluster_interval(values, groups, draws=draws)["ci95"]
            covered, widths = covered + (low <= truth <= high), widths + [high - low]
            low, high = cluster_interval(values.mean(axis=0), np.arange(len(groups)), draws=draws)["ci95"]
            naive += low <= truth <= high
        out["coverage"][name] = {"covered": round(covered / simulations, 3), "mean_width": round(float(np.mean(widths)), 4), "covered_if_groups_and_draws_are_ignored": round(naive / simulations, 3)}
    out["simulations"] = simulations
    out["monte_carlo_error"] = round(float(np.sqrt(0.95 * 0.05 / simulations)), 4)
    return out


# ---------------------------------------------------------------- metrics

def ranks_both_ways(row: np.ndarray, g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Ranks of the relevant sections as the project counts them, and with every place given out once.

    The project counts strictly higher scores, so equal scores share the best place. The second version
    puts equal irrelevant sections first and gives equal relevant sections places one after the other."""
    shared = np.sort([(row > row[p]).sum() + 1 for p in g])
    scores = np.sort(row[g])[::-1]
    rest = np.delete(row, g)
    return shared, np.array([(rest >= x).sum() + j + 1 for j, x in enumerate(scores)])


def ndcg10(ranks: np.ndarray) -> float:
    return float((1 / np.log2(ranks[ranks <= 10] + 1)).sum() / (1 / np.log2(np.arange(1, min(len(ranks), 10) + 1) + 1)).sum())


def average_precision(ranks: np.ndarray, cutoff: float = np.inf) -> float:
    return float((np.arange(1, len(ranks) + 1) / ranks)[ranks <= cutoff].sum() / len(ranks))


def check_metrics() -> dict:
    published = import_script("published", "107_published_benchmarks.py")
    original, seen = published.ranking_metrics, []

    def record(scores, gold, names):
        ranks = [ranks_both_ways(row, np.asarray(g)) for row, g in zip(scores, gold)]
        seen.append({"whole_ranking": np.mean([average_precision(a) for a, _ in ranks]), "cut_at_100": np.mean([average_precision(a, 100) for a, _ in ranks]),
                     "whole_ranking_each_place_once": np.mean([average_precision(b) for _, b in ranks]), "questions_with_ties": sum(not np.array_equal(a, b) for a, b in ranks)})
        return original(scores, gold, names)

    published.ranking_metrics = record
    published.systems_on_split("bsard", 0, "intfloat/multilingual-e5-small")
    names = ("frozen encoder", "fixed list of common sections", "vote of the nearest training questions", "adapter")
    out = {"bsard_average_precision": {name: {k: round(float(v), 4) for k, v in x.items()} for name, x in zip(names, seen)}, "equal_scores": {}}
    before = json.loads((RUNS / "answered_before_v1.json").read_text(encoding="utf-8"))["results"]
    shared = import_script("answered_before", "103_answered_before.py")
    for name in BENCHMARKS:
        d, _ = collection(name)
        target, ranks = d["index"].centroids(), {"frozen": [], "nearest_questions": [], "adapter": []}
        for (train, test), settings in zip(d["splits"], before[name]["settings_per_split"]):
            adapter = AnsweredQuestionAdapter.fit(d["q"][train], [d["gold"][i] for i in train], target, *settings)
            neighbours = shared.choose_neighbours(d, train)
            for at in range(0, len(test), 64):
                block = test[at: at + 64]
                q = d["q"][block]
                for system, scores in (("frozen", d["index"].scores(q)), ("nearest_questions", shared.nearest_scores(d, train, q, neighbours)), ("adapter", d["index"].scores(adapter.transform(q), adapter.votes(q)))):
                    ranks[system] += [ranks_both_ways(row, np.unique(d["gold"][i])) for i, row in zip(block, scores)]
        out["equal_scores"][name] = {system: {
            "questions_with_ties": sum(not np.array_equal(a, b) for a, b in pairs), "questions_with_ndcg10_above_1": sum(ndcg10(a) > 1 + 1e-9 for a, _ in pairs),
            "hit10": [round(float(np.mean([r[v][0] <= 10 for r in pairs])), 4) for v in (0, 1)], "ndcg10": [round(float(np.mean([ndcg10(r[v]) for r in pairs])), 4) for v in (0, 1)],
        } for system, pairs in ranks.items()}
    out["order"] = "[as the project counts, each place given out once and ties against us]"
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--adapter-run", default="answered_question_adapter_v2")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    out_path = RUNS / f"{args.run_id}.json"
    if out_path.exists():
        raise FileExistsError(f"Frozen output exists: {out_path}. Choose a new --run-id.")
    started, results = time.time(), {}
    for name, check in (("folds", check_folds), ("pairs", check_pairs), ("interval", check_interval), ("metrics", check_metrics)):
        results[name] = check()
        print(f"== {name} ({time.time() - started:.0f} s)\n{json.dumps(results[name], ensure_ascii=False)[:3500]}", flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        results["distinct"] = check_distinct(pool)
        print(f"== distinct ({time.time() - started:.0f} s)\n" + json.dumps(results["distinct"], indent=1), flush=True)
        copies = {name: pool.submit(check_copies, name) for name in ("ilsic", "stard", "dhara", "bsard")}
        results["copies"] = {name: copies[name].result() for name in BENCHMARKS}
        print(f"== copies ({time.time() - started:.0f} s)\n" + json.dumps({n: r["gain_hit10"] for n, r in results["copies"].items()}, indent=1), flush=True)
        results["settings"] = check_settings(pool, args.adapter_run)
        print(f"== settings ({time.time() - started:.0f} s)\n" + json.dumps({n: r["choices_that_moved"] for n, r in results["settings"].items()}, indent=1), flush=True)
    out_path.write_text(json.dumps({"run_id": args.run_id, "script": "scripts/112_audit_demand_method.py", "status": "audit of frozen runs, exploratory", "adapter_run": args.adapter_run,
                                    "results": results, "seconds": round(time.time() - started)}, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    print(f"wrote {out_path} after {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
