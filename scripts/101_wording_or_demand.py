"""Why do synthetic training questions fail: how they are worded, or which sections they are about?

    python scripts/101_wording_or_demand.py --run-id <new_id>                   # ~6 min on CPU
    python scripts/101_wording_or_demand.py --encode-ilsic                      # once, ~20 min on CPU

Earlier work compares "real" with "synthetic" training questions, but the two differ in
two ways at once: real questions are worded by lay people AND they are about the
sections lay people ask about, as often as they ask about them. This script separates
the two. Each training set is a list of (question, section) pairs. Two sets that differ
only in wording use exactly the same sections the same number of times.

    demand   natural   sections drawn as often as citizens ask about them
             other     Dhara: every asked section once. ILSIC: sections drawn as often
                       as they occur in the court cases behind the synthetic questions
    wording  citizen   a question a citizen asked
             synthetic a generated question with the same section as its label

The learner is the adapter of src/dhara/adapter.py. How much wording matters depends on its
settings, so four variants are reported, and the effects at every setting:

    tuned      similarity width and vote weight chosen separately for each training set, on
               citizen questions that are neither trained on nor tested. The main comparison,
               because no training set is held back by settings that suit another one
    adapter    the default settings everywhere
    move_only  the default settings without votes, the step that uses labels most directly
    linear     linear similarity without votes, the learner of the first version

Dhara: 5 folds by source case, BGE-M3 index, synthetic questions of train_full_v1
(story-style Bangla templates of scripts/14). Their labels come from two places. Sections
named by hand for a topic (`anchor`) are good. Sections found by keyword matching
(`topic_signature`) were wrong in about 8 of 10 cases when we read them, so they are left
out.
The block `articles` tests the same cells on advocate articles (development part), whose
authors choose other topics than the people who write to a newspaper.
ILSIC (Indian forum questions, English): the official test split, BGE-small-en, and the
authors' own GPT-4o-mini rewrites of court facts. Exploratory on both.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import lzma
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dhara.adapter import AnsweredQuestionAdapter, answer_counts, question_blind_scores, unit  # noqa: E402
from dhara.provision_eval import METRICS, ProvisionIndex, cluster_interval, group_folds  # noqa: E402

INDEX = Path("models/index_bge_m3_acttitle_v1")
CORPUS = Path("data/processed/corpus_v1.jsonl")
PROBES = Path("data/processed/probe_questions_v2.jsonl")
SYNTHETIC = Path("data/processed/train_full_v1.jsonl")
SYNTHETIC_VECTORS = Path("models/index_bge_m3_zeroshot_v1/train_full_query")
ADVOCATE = Path("data/processed/advocate_citations_v1.jsonl")
ILSIC = Path("data/external/statute_benchmarks")
ILSIC_VECTORS = Path("models/ilsic_bge_small_en")
ILSIC_MODEL, ILSIC_PREFIX = "BAAI/bge-small-en-v1.5", "Represent this sentence for searching relevant passages: "
SYNTHETIC_SAMPLE = 5000
DRAWS, DRAWS_FOR_SETTINGS = 10, 3  # training sets drawn per cell; those used to choose settings
WIDTHS, VOTES = (0.2, 0.3, 0.4, 0.6, 1.0, None), (0.0, 0.2, 0.4, 0.8)  # width None is linear similarity
FIXED = {"adapter": (0.3, 0.4), "move_only": (0.3, 0.0), "linear": (None, 0.0)}
VARIANTS = ("tuned", *FIXED)
VALIDATION = 500  # ILSIC questions set aside for choosing settings
REPORTED = ("hit10", "ndcg10", "recall10")


def read_jsonl(path: Path) -> list[dict]:
    opener = lzma.open(path, "rt", encoding="utf-8") if path.suffix == ".xz" else path.open(encoding="utf-8")
    with opener as fh:
        return [json.loads(line) for line in fh if line.strip()]


def with_trusted_labels(rows: list[dict]) -> list[dict]:
    """Drop the labels of train_full_v1 that a keyword match produced. Other files carry no `label_source`."""
    return [r for r in rows if r.get("label_source", "anchor") == "anchor"]


class Side:
    """Questions of one wording, with their section labels."""

    def __init__(self, vectors: np.ndarray, labels: list[list[int]]):
        self.vectors, self.labels = vectors, labels
        self.by_section = defaultdict(list)
        for row, sections in enumerate(labels):
            for g in sections:
                self.by_section[int(g)].append(row)

    def least_used(self, sections: list[int], rng) -> list[int]:
        """One question per requested section, repeating a question only when the others are used up."""
        used, rows = Counter(), []
        for g in sections:
            options = rng.permutation(self.by_section[g])
            row = int(min(options, key=lambda r: used[r]))
            used[row] += 1
            rows.append(row)
        return rows


def pairs_from(side: Side, rows, other: Side, rng, size=None, once: bool = False) -> tuple[list[int], list[int]]:
    """Walk `side` in random order; keep one label per question that `other` also covers."""
    kept, sections, seen = [], [], set()
    for row in rng.permutation(rows):
        options = [int(g) for g in side.labels[row] if int(g) in other.by_section and not (once and int(g) in seen)]
        if options:
            g = int(rng.choice(options))
            kept.append(int(row))
            sections.append(g)
            seen.add(g)
        if size and len(kept) == size:
            break
    return kept, sections


def train_and_score(index, target, vectors, answers, queries, gold, settings=None) -> dict[tuple, dict]:
    """Metrics for every (width, vote) after training on `vectors` with their answering sections."""
    settings = [(w, v) for w in WIDTHS for v in VOTES] if settings is None else settings
    out = {}
    for width in dict.fromkeys(w for w, _ in settings):
        adapter = AnsweredQuestionAdapter.fit(vectors, answers, target, ridge=1.0 if width is None else 0.1, width=width, vote=1.0)
        rows, votes = adapter.votes(queries)
        parts = index.evaluate_many(adapter.transform(queries), gold, {v: (rows, v * votes) for w, v in settings if w == width}, with_acts=False)
        out |= {(width, v): {m: part[m] for m in REPORTED} for v, part in parts.items()}
    return out


def best(validation: list[dict[tuple, dict]]) -> tuple:
    """The setting with the highest nDCG@10 on the validation questions, averaged over draws."""
    return max(validation[0], key=lambda setting: np.mean([run[setting]["ndcg10"].mean() for run in validation]))


def stack(runs: list[dict]) -> dict:
    """One row per training draw, so that intervals can resample the draws."""
    return {m: np.stack([r[m] for r in runs]) for m in REPORTED}


def average(runs: list[dict]) -> dict:
    return {m: x.mean(axis=0) for m, x in stack(runs).items()}


def compare(scores: dict, base: dict, groups) -> dict:
    return {m: {"value": cluster_interval(scores[m], groups), "minus_baseline": cluster_interval(scores[m] - base[m], groups)} for m in REPORTED}


def effects(citizen_natural, synthetic_natural, citizen_other, synthetic_other) -> dict[str, np.ndarray]:
    """Per-question effects from the four cells, all at the same training size."""
    a, b, c, d = citizen_natural, synthetic_natural, citizen_other, synthetic_other
    demand, wording = (a + b - c - d) / 2, (a + c - b - d) / 2
    return {"demand": demand, "wording": wording, "demand_minus_wording": demand - wording, "demand_in_citizen_wording": a - c, "demand_in_synthetic_wording": b - d,
            "wording_under_natural_demand": a - b, "wording_under_other_demand": c - d}


def factorial(cells: dict, pairs, groups) -> dict:
    """The two main effects at equal training size, and which is larger. `pairs` lists (natural, other) demand cells."""
    out = {}
    for natural, other in pairs:
        for variant in cells[natural]["citizen"]:
            four = [stack(cells[d][w][variant]) for d in (natural, other) for w in ("citizen", "synthetic")]
            entry = {m: {name: cluster_interval(x, groups) | {"by_draw": x.mean(axis=1).round(4).tolist()} for name, x in effects(*(cell[m] for cell in four)).items()} for m in REPORTED}
            out[f"{natural[0]} vs {other[0]}/{variant}"] = entry
            h = entry["hit10"]
            print(f"  {natural[0]} vs {other[0]} ({variant}): " + "  ".join(f"{k} {h[k]['mean']:+.3f} {h[k]['ci95']}" for k in ("demand", "wording", "demand_minus_wording")), flush=True)
    return out


def at_every_setting(grid: dict, pairs, groups) -> dict:
    """The effects of `factorial` when all four cells use one setting, for each setting."""
    out = {}
    for natural, other in pairs:
        table = out[f"{natural[0]} vs {other[0]}"] = {}
        for setting in grid[natural]["citizen"][0]:
            four = [stack([run[setting] for run in grid[d][w]]) for d in (natural, other) for w in ("citizen", "synthetic")]
            table[f"width {setting[0]}, vote {setting[1]}"] = {
                "hit10_of_the_cells": [round(float(cell["hit10"].mean()), 4) for cell in four],
                **{m: {k: cluster_interval(x, groups) for k, x in list(effects(*(cell[m] for cell in four)).items())[:3]} for m in ("hit10", "ndcg10")}}
        low, high = ({k: f(e["hit10"][k]["mean"] for e in table.values()) for k in ("demand", "wording")} for f in (min, max))
        print(f"  {natural[0]} vs {other[0]}, over {len(table)} settings: demand {low['demand']:+.3f} to {high['demand']:+.3f}, wording {low['wording']:+.3f} to {high['wording']:+.3f}", flush=True)
    return out


def per_question(cells: dict, zero: dict, ids: list[str]) -> list[dict]:
    """Hit@10 and nDCG@10 of every question, averaged over the training draws."""
    columns = {"zero_shot": zero}
    for (demand, _), by_wording in cells.items():
        columns |= {f"{demand}/{w}/{v}": average(runs) for w, variants in by_wording.items() for v, runs in variants.items()}
    return [{"id": q, **{name: [round(float(c[m][i]), 4) for m in ("hit10", "ndcg10")] for name, c in columns.items()}} for i, q in enumerate(ids)]


def report(cells: dict, zero: dict, groups) -> dict:
    out = {}
    for (demand, size), by_wording in cells.items():
        for variant in by_wording["citizen"]:
            citizen, synthetic = (stack(by_wording[w][variant]) for w in ("citizen", "synthetic"))
            entry = {"training_pairs": size, "citizen_wording": compare(citizen, zero, groups), "synthetic_wording": compare(synthetic, zero, groups),
                     "citizen_minus_synthetic": compare(citizen, synthetic, groups)}
            out[f"{demand}/{variant}"] = entry
            c, y, d = (entry[k]["hit10"] for k in ("citizen_wording", "synthetic_wording", "citizen_minus_synthetic"))
            print(f"  {demand:26s} {variant:18s} pairs {size:4d}  citizen {c['value']['mean']:.3f} ({c['minus_baseline']['mean']:+.3f} {c['minus_baseline']['ci95']})"
                  f"  synthetic {y['value']['mean']:.3f} ({y['minus_baseline']['mean']:+.3f} {y['minus_baseline']['ci95']})"
                  f"  wording {d['minus_baseline']['mean']:+.3f} {d['minus_baseline']['ci95']}", flush=True)
    return out


def question_vectors(source: Path, texts: list[str], device: str) -> np.ndarray:
    """BGE-M3 vectors of the sorted unique questions of `source`; encoded once and cached."""
    cache = SYNTHETIC_VECTORS if source == SYNTHETIC else Path("models/dhara_synthetic") / source.stem
    fingerprint = hashlib.sha1("\n".join(texts).encode("utf-8")).hexdigest()
    if not cache.with_suffix(".npy").exists():
        import torch
        from sentence_transformers import SentenceTransformer

        from dhara.normalize import light

        torch.set_num_threads(4)
        cache.parent.mkdir(parents=True, exist_ok=True)
        model = SentenceTransformer("BAAI/bge-m3", revision="5617a9f61b028005a4858fdac845db406aefb181", device=device)
        model.max_seq_length = 512
        np.save(cache.with_suffix(".npy"), model.encode([light(t) for t in texts], batch_size=32, normalize_embeddings=True, convert_to_numpy=True))
        cache.with_suffix(".fingerprint").write_text(fingerprint, encoding="utf-8")
    if cache.with_suffix(".fingerprint").read_text(encoding="utf-8").strip() != fingerprint:
        raise ValueError(f"{cache}.npy does not match {source}")
    return unit(np.load(cache.with_suffix(".npy")).astype(np.float32))


class DharaPairs:
    """Both wordings of the Dhara training questions, and the pairs each cell of the design trains on."""

    DEMANDS = ("each asked section once", "natural, same size", "natural, all")

    def __init__(self, synthetic: Path = SYNTHETIC, device: str = "cpu") -> None:
        self.index = ProvisionIndex.load(INDEX, CORPUS)
        self.probes = read_jsonl(PROBES)
        self.queries = np.load(INDEX / "probe_query_v2.npy").astype(np.float32)
        self.gold = [self.index.rows(p["gold_provision_ids"]) for p in self.probes]
        self.case = [p["qid"].rsplit("_", 1)[0] for p in self.probes]
        self.folds = group_folds(self.case)
        rows = read_jsonl(synthetic)
        self.synthetic_texts = sorted({r["question_bn"] for r in rows})
        vectors = question_vectors(synthetic, self.synthetic_texts, device)
        at, labels = {t: i for i, t in enumerate(self.synthetic_texts)}, [set() for _ in self.synthetic_texts]
        for r in with_trusted_labels(rows):
            labels[at[r["question_bn"]]].update(self.index.position[g] for g in r["gold_provision_ids"] if g in self.index.position)
        self.synthetic = Side(vectors, [sorted(x) for x in labels])
        self.groups = {at[r["question_bn"]]: r["group"] for r in rows if "group" in r}  # section groups of scripts/105
        self.citizen = Side(self.queries, [g.tolist() for g in self.gold])

    def draw(self, demand: str, draw: int, leave_out: tuple[int, ...], size: int | None = None) -> tuple[list[int], dict]:
        """Sections of the training pairs, and for each wording the question row that goes with each section.

        No question of the folds in `leave_out` is used."""
        rng = np.random.default_rng([draw, *leave_out])
        train = np.flatnonzero(~np.isin(self.folds, leave_out))
        kept, sections = pairs_from(self.citizen, train, self.synthetic, rng, once=demand.startswith("each"), size=size if "same" in demand else None)
        return sections, {"citizen": (self.citizen, kept), "synthetic": (self.synthetic, self.synthetic.least_used(sections, rng))}

    def flat_size(self, leave_out=((0,), (1,), (2,), (3,), (4,))) -> int:
        """Average number of pairs when each asked section is used once; the natural cell gets as many."""
        return round(float(np.mean([len(self.draw("each asked section once", draw, out)[0]) for draw in range(DRAWS) for out in leave_out])))


@functools.lru_cache(maxsize=1)
def dhara_data(synthetic: Path, device: str) -> tuple:
    d = DharaPairs(synthetic, device)
    return d, d.index.centroids()


def dhara_fold(synthetic: Path, device: str, k: int) -> dict:
    """Test fold k: every cell at every setting, and the setting its next fold would have chosen."""
    d, target = dhara_data(synthetic, device)
    v, size, out = (k + 1) % 5, d.flat_size(), {}

    def run(demand, draw, leave_out, questions):
        sections, chosen = d.draw(demand, draw, leave_out, size)
        return len(sections), {w: train_and_score(d.index, target, side.vectors[rows], [[g] for g in sections], d.queries[questions], [d.gold[i] for i in questions])
                               for w, (side, rows) in chosen.items()}

    test, held = np.flatnonzero(d.folds == k), np.flatnonzero(d.folds == v)
    for demand in d.DEMANDS:
        validation = [run(demand, draw, (k, v), held)[1] for draw in range(DRAWS_FOR_SETTINGS)]
        tested = [run(demand, draw, (k,), test) for draw in range(DRAWS)]
        out[demand] = {"size": np.mean([n for n, _ in tested]), "grid": {w: [scores[w] for _, scores in tested] for w in ("citizen", "synthetic")},
                       "chosen": {w: best([scores[w] for scores in validation]) for w in ("citizen", "synthetic")}}
    return out


def with_variants(grid: list[dict], chosen: list[tuple] | None) -> dict[str, list[dict]]:
    """Pick the reported variants out of the full grid. `chosen` holds the tuned setting of each run."""
    out = {} if chosen is None else {"tuned": [run[c] for run, c in zip(grid, chosen)]}
    return out | {name: [run[setting] for run in grid] for name, setting in FIXED.items()}


def dhara(pool, synthetic: Path = SYNTHETIC, device: str = "cpu") -> tuple[dict, list[dict]]:
    d, target = dhara_data(synthetic, device)
    index, n = d.index, len(d.probes)
    zero = index.evaluate(d.queries, d.gold)
    parts = list(pool.map(dhara_fold, [synthetic] * 5, [device] * 5, range(5)))
    cells, grids, settings = {}, {}, {}
    for demand in d.DEMANDS:
        key = (demand, round(float(np.mean([part[demand]["size"] for part in parts]))))
        cells[key], grids[key] = {}, {}
        for w in ("citizen", "synthetic"):
            def gather(pick):
                """One array per metric for all questions, filled fold by fold, for each draw."""
                runs = [{m: np.zeros(n) for m in REPORTED} for _ in range(DRAWS)]
                for k, part in enumerate(parts):
                    for run, got in zip(runs, part[demand]["grid"][w]):
                        for m in REPORTED:
                            run[m][d.folds == k] = got[pick(part[demand]["chosen"][w])][m]
                return runs

            by_setting = {s: gather(lambda _: s) for s in parts[0][demand]["grid"][w][0]}
            grids[key][w] = [{s: runs[draw] for s, runs in by_setting.items()} for draw in range(DRAWS)]
            cells[key][w] = {"tuned": gather(lambda chosen: chosen)} | {name: by_setting[s] for name, s in FIXED.items()}
            settings[f"{demand}/{w}"] = [part[demand]["chosen"][w] for part in parts]
    covered = [g for g in d.citizen.by_section if g in d.synthetic.by_section]
    print(f"Dhara: zero-shot Hit@10 {zero['hit10'].mean():.3f}")
    out = {"questions": n, "synthetic_questions": len(d.synthetic_texts), "synthetic_sections": len(d.synthetic.by_section), "asked_sections": len(d.citizen.by_section),
           "asked_sections_with_a_synthetic_question": len(covered), "tuned_settings_per_fold": settings,
           "zero_shot": {m: cluster_interval(zero[m], d.case) for m in REPORTED}, "cells": report(cells, zero, d.case)}
    once, same = list(cells)[:2]
    out["effects"] = factorial(cells, [(same, once)], d.case)
    out["effects_at_every_setting"] = at_every_setting(grids, [(same, once)], d.case)

    # Every synthetic question with all its sections: the demand is whatever its author chose.
    def everything(rows: list[int]) -> dict:
        scores = train_and_score(index, target, d.synthetic.vectors[rows], [d.synthetic.labels[i] for i in rows], d.queries, d.gold, list(FIXED.values()))
        return {"training_questions": len(rows)} | {name: compare(scores[s], zero, d.case) for name, s in FIXED.items()}

    rows = [i for i, sections in enumerate(d.synthetic.labels) if sections]
    out["all_synthetic_questions"] = {"on_sections_citizens_asked_about": sum(any(g in d.citizen.by_section for g in d.synthetic.labels[i]) for i in rows)} | everything(rows)
    for group in sorted(set(d.groups.values())):  # everything a generator wrote for one group of sections, whatever citizens asked
        out[f"whole_group_{group}"] = everything([i for i, g in d.groups.items() if g == group and d.synthetic.labels[i]])
    for name, entry in out.items():
        if name.startswith(("all_synthetic", "whole_group")):
            print(f"  {name}, {entry['training_questions']}: " + "  ".join(f"{v} {entry[v]['hit10']['minus_baseline']}" for v in FIXED))
    return out, per_question(cells, zero, [p["qid"] for p in d.probes])


def articles() -> tuple[dict, list[dict]]:
    """The same cells, trained on pairs from all questions and tested on articles that advocates wrote."""
    d, target = dhara_data(SYNTHETIC, "cpu")
    items = {r["item_id"]: r for r in read_jsonl(ADVOCATE) if r["kind"] == "article" and r["part"] == "development"}
    names = sorted(items)
    gold, views = [d.index.rows(items[n]["cited_provision_ids"]) for n in names], []
    for view in ("advocate_title", "advocate_title_opening"):  # private vectors of scripts/99; an article's score is the mean of the two
        at = {name: i for i, name in enumerate(json.loads((INDEX / f"{view}_query.json").read_text(encoding="utf-8")))}
        views.append(np.load(INDEX / f"{view}_query.npy")[[at[n] for n in names]])
    zero, size = average([d.index.evaluate(v, gold) for v in views]), d.flat_size([()])
    cells = {}
    for demand in d.DEMANDS:
        grid, sizes = {"citizen": [], "synthetic": []}, []
        for draw in range(DRAWS):
            sections, chosen = d.draw(demand, draw, (), size)
            sizes.append(len(sections))
            for w, (side, rows) in chosen.items():
                parts = [train_and_score(d.index, target, side.vectors[rows], [[g] for g in sections], v, gold, list(FIXED.values())) for v in views]
                grid[w].append({s: average([part[s] for part in parts]) for s in FIXED.values()})
        cells[demand, round(float(np.mean(sizes)))] = {w: with_variants(runs, None) for w, runs in grid.items()}
    print(f"advocate articles: n={len(names)}, zero-shot Hit@10 {zero['hit10'].mean():.3f}")
    out = {"articles": len(names), "zero_shot": {m: cluster_interval(zero[m], names) for m in REPORTED}, "cells": report(cells, zero, names)}
    once, same = list(cells)[:2]
    out["effects"] = factorial(cells, [(same, once)], names)
    return out, per_question(cells, zero, names)


def encode_ilsic() -> None:
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(4)
    ILSIC_VECTORS.mkdir(parents=True, exist_ok=True)
    sections = json.loads((ILSIC / "ilsic_section-formal-texts.json").read_text(encoding="utf-8"))
    pick = synthetic_sample()
    model = SentenceTransformer(ILSIC_MODEL, device="cpu")
    model.max_seq_length = 384
    for name, texts in (("sections", [f"{n}. {t}" for n, t in sections.items()]),
                        ("test", [ILSIC_PREFIX + r["instruction"] for r in read_jsonl(ILSIC / "ilsic_lay-test.jsonl.xz")]),
                        ("train", [ILSIC_PREFIX + r["instruction"] for r in read_jsonl(ILSIC / "ilsic_lay-train.jsonl.xz")]),
                        ("synthetic", [ILSIC_PREFIX + r["instruction"] for r in pick])):
        np.save(ILSIC_VECTORS / f"{name}.npy", model.encode(texts, batch_size=32, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False).astype(np.float32))
        print(f"encoded {len(texts)} {name}", flush=True)


def synthetic_sample() -> list[dict]:
    import random

    return random.Random(0).sample(read_jsonl(ILSIC / "ilsic_syn-train.jsonl.xz"), SYNTHETIC_SAMPLE)


@functools.lru_cache(maxsize=1)
def ilsic_data() -> dict:
    names = list(json.loads((ILSIC / "ilsic_section-formal-texts.json").read_text(encoding="utf-8")))
    vectors = {n: np.load(ILSIC_VECTORS / f"{n}.npy") for n in ("sections", "test", "train", "synthetic")}
    index = ProvisionIndex.from_chunks(vectors["sections"], names, [n.split(" of ", 1)[1] for n in names], ["english"] * len(names))

    def labels(rows):
        return [sorted({index.position[a] for a in r["answer"] if a in index.position}) for r in rows]

    gold, train = (labels(read_jsonl(ILSIC / f"ilsic_lay-{part}.jsonl.xz")) for part in ("test", "train"))
    valid = [i for i, g in enumerate(train) if g]
    held = sorted(np.random.default_rng(0).permutation(valid)[:VALIDATION].tolist())
    return {"index": index, "target": index.centroids(), "vectors": vectors, "gold": gold, "train": train, "valid": valid, "held": held,
            "pool": np.setdiff1d(np.arange(len(train)), held), "synthetic": Side(vectors["synthetic"], labels(synthetic_sample()))}


def ilsic_cell(demand: str, size: int, draw: int) -> dict:
    """Both wordings of one training set, scored at every setting on the test and the validation questions."""
    d = ilsic_data()
    rng, held = np.random.default_rng([draw, size]), set(d["held"])
    citizen, synthetic = Side(d["vectors"]["train"], [[] if i in held else g for i, g in enumerate(d["train"])]), d["synthetic"]
    if demand == "natural":
        kept, sections = pairs_from(citizen, d["pool"], synthetic, rng, size)
        chosen = {"citizen": (citizen, kept), "synthetic": (synthetic, synthetic.least_used(sections, rng))}
    else:
        kept, sections = pairs_from(synthetic, np.arange(SYNTHETIC_SAMPLE), citizen, rng, size)
        chosen = {"synthetic": (synthetic, kept), "citizen": (citizen, citizen.least_used(sections, rng))}
    queries = np.concatenate([d["vectors"]["test"], d["vectors"]["train"][d["held"]]])
    n, out = len(d["gold"]), {}
    for w, (side, rows) in chosen.items():
        scores = train_and_score(d["index"], d["target"], side.vectors[rows], [[g] for g in sections], queries, d["gold"] + [d["train"][i] for i in d["held"]])
        out[w] = {"test": {s: {m: x[:n] for m, x in part.items()} for s, part in scores.items()}, "validation": {s: {m: x[n:] for m, x in part.items()} for s, part in scores.items()}}
    return out


def ilsic(pool) -> tuple[dict, list[dict]]:
    d = ilsic_data()
    index, target, test, gold = d["index"], d["target"], d["vectors"]["test"], d["gold"]
    groups, n_sections = list(range(len(gold))), len(index.names)
    zero, counts = index.evaluate(test, gold), answer_counts(d["train"], n_sections)
    blind = index.evaluate(np.zeros_like(test), gold, question_blind_scores(d["train"], n_sections))
    out = {"questions": len(gold), "sections": n_sections, "encoder": ILSIC_MODEL, "zero_shot": {m: cluster_interval(zero[m], groups) for m in REPORTED}, "question_blind": compare(blind, zero, groups),
           "popularity_only": {str(w): compare(index.evaluate(test, gold, w * np.log1p(counts)), zero, groups) for w in (0.01, 0.02, 0.04)}, "curve": {}}
    jobs = [(demand, size, draw) for size in (400, 2000) for demand in ("court cases", "natural") for draw in range(DRAWS)]
    parts = {job: pool.submit(ilsic_cell, *job) for job in jobs}
    print(f"ILSIC: zero-shot Hit@10 {zero['hit10'].mean():.3f}, question-blind {blind['hit10'].mean():.3f}")
    for size in (50, 100, 400, 1600, len(d["train"])):
        runs = []
        for draw in range(DRAWS if size < len(d["train"]) else 1):
            rows = np.random.default_rng(draw).permutation(d["valid"])[:size]
            runs.append(train_and_score(index, target, d["vectors"]["train"][rows], [d["train"][i] for i in rows], test, gold, list(FIXED.values())))
        out["curve"][str(size)] = {name: compare(stack([run[s] for run in runs]), zero, groups) for name, s in FIXED.items()}
        print(f"  {size} answered questions: " + "  ".join(f"{name} {out['curve'][str(size)][name]['hit10']['value']['mean']:.3f}" for name in FIXED), flush=True)
    cells, grids, out["tuned_settings"] = {}, {}, {}
    for size in (400, 2000):
        for demand in ("court cases", "natural"):
            key, runs = (f"{demand}, {size}", size), [parts[demand, size, draw].result() for draw in range(DRAWS)]
            cells[key], grids[key] = {}, {}
            for w in ("citizen", "synthetic"):
                grids[key][w] = [run[w]["test"] for run in runs]
                setting = best([run[w]["validation"] for run in runs[:DRAWS_FOR_SETTINGS]])
                cells[key][w] = with_variants(grids[key][w], [setting] * DRAWS)
                out["tuned_settings"][f"{key[0]}/{w}"] = setting
    pairs = [((f"natural, {n}", n), (f"court cases, {n}", n)) for n in (400, 2000)]
    out["cells"] = report(cells, zero, groups)
    out["effects"] = factorial(cells, pairs, groups)
    out["effects_at_every_setting"] = at_every_setting(grids, pairs, groups)
    return out, per_question(cells, zero, [str(i) for i in groups])


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-id")
    parser.add_argument("--encode-ilsic", action="store_true", help="encode the ILSIC texts and stop")
    parser.add_argument("--dhara-synthetic", type=Path, default=SYNTHETIC, help="another file of synthetic questions, for example from scripts/105; skips ILSIC")
    parser.add_argument("--workers", type=int, default=4, help="processes; each needs about 0.6 GB")
    parser.add_argument("--device", default="cpu", help="for encoding a new --dhara-synthetic file")
    args = parser.parse_args()
    if args.encode_ilsic:
        encode_ilsic()
        return
    if not args.run_id:
        parser.error("--run-id is required")
    out_path = Path("results/runs") / f"{args.run_id}.json"
    if out_path.exists():
        raise FileExistsError(f"Frozen output exists: {out_path}. Choose a new --run-id.")
    started = time.time()
    with ProcessPoolExecutor(args.workers) as pool:
        if args.dhara_synthetic != SYNTHETIC:
            dhara_data(args.dhara_synthetic, args.device)  # encode here, before several workers would do it
            runs = {"dhara": dhara(pool, args.dhara_synthetic, args.device)}
        else:
            extra = pool.submit(articles)
            runs = {"dhara": dhara(pool), "articles": extra.result(), "ilsic": ilsic(pool)}
    out_path.write_text(json.dumps({"run_id": args.run_id, "script": "scripts/101_wording_or_demand.py", "status": "exploratory", "grid": {"width": WIDTHS, "vote": VOTES, "ridge": "0.1, or 1.0 with linear similarity"}, "fixed_variants": FIXED, "dhara_synthetic": args.dhara_synthetic.as_posix(), "training_draws": DRAWS,
                                    "interval": "95% percentile bootstrap, 10,000 samples, over source cases (Dhara), articles or questions (ILSIC) and over the training draws; differences are paired",
                                    "results": {name: r for name, (r, _) in runs.items()},
                                    "per_query": {name: {"columns": "[Hit@10, nDCG@10]", "rows": rows} for name, (_, rows) in runs.items()}, "seconds": round(time.time() - started)}, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    print(f"wrote {out_path} after {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
