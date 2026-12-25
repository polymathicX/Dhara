"""Score query vectors against a frozen index at provision level, in small memory blocks.

A long section is stored as several chunks that share one citation, so every metric
here is computed after collapsing chunks to provisions by their best score, as in
scripts/78_unified_benchmark.py. That script ranks one question at a time from a
Python list; the adapter experiments score hundreds of configurations, so this
module does the same arithmetic on arrays. tests/test_provision_eval.py checks that
both give the same numbers.
"""

from __future__ import annotations

import functools
import json
import math
import pathlib
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .adapter import unit

# act_precision5: share of the first five provisions that belong to a relevant Act. It falls when a
# system fills the list with common but unrelated sections, which Hit@10 does not notice.
METRICS = ("hit1", "hit10", "hit100", "ndcg10", "recall10", "act_hit10", "act_precision5")


@dataclass
class ProvisionIndex:
    vectors: np.ndarray   # (chunks, d), sorted so that chunks of one provision are adjacent
    starts: np.ndarray    # first chunk row of each provision
    names: list[str]      # provision IDs
    acts: np.ndarray      # Act number of each provision
    english: np.ndarray   # provision text is English

    def __post_init__(self) -> None:
        self._act_order = np.argsort(self.acts, kind="stable")
        self._act_starts = np.flatnonzero(np.r_[True, np.diff(self.acts[self._act_order]) > 0])
        self.position = {name: i for i, name in enumerate(self.names)}

    @classmethod
    def from_chunks(cls, vectors, provision_ids: Sequence[str], act_ids: Sequence[str], languages: Sequence[str]) -> "ProvisionIndex":
        names, first, inverse = np.unique(np.asarray(provision_ids), return_index=True, return_inverse=True)
        order = np.argsort(inverse, kind="stable")
        starts = np.flatnonzero(np.r_[True, np.diff(inverse[order]) > 0])
        acts = np.unique(np.asarray(act_ids)[first], return_inverse=True)[1]
        english = np.asarray(languages)[first] == "english"
        return cls(np.asarray(vectors, dtype=np.float32)[order], starts, names.tolist(), acts, english)

    @classmethod
    def load(cls, index: pathlib.Path, corpus: pathlib.Path) -> "ProvisionIndex":
        fields = {}
        with corpus.open(encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                fields[row["chunk_id"]] = (row["provision_id"], row["act_id"], row["language"])
        chunks = [fields[c] for c in json.loads((index / "chunk_ids.json").read_text(encoding="utf-8"))]
        return cls.from_chunks(np.load(index / "embeddings.npy"), *zip(*chunks))

    def centroids(self) -> np.ndarray:
        """Unit mean chunk vector of each provision, used as the adapter's regression target."""
        ends = np.r_[self.starts[1:], len(self.vectors)]
        return unit(np.stack([self.vectors[a:b].mean(axis=0) for a, b in zip(self.starts, ends)])).astype(np.float32)

    def rows(self, provision_ids: Sequence[str]) -> np.ndarray:
        return np.array([self.position[p] for p in provision_ids], dtype=int)

    def scores(self, queries: np.ndarray, bonus=0.0) -> np.ndarray:
        """Provision scores of every query. `bonus` is one value per provision, or `(rows, values)`
        with one value per query for those provisions, as `AnsweredQuestionAdapter.votes` returns."""
        return add_bonus(np.maximum.reduceat(np.asarray(queries, dtype=np.float32) @ self.vectors.T, self.starts, axis=1), bonus)

    def evaluate(self, queries: np.ndarray, gold: Sequence[Sequence[int]], bonus=0.0, block: int = 32) -> dict[str, np.ndarray]:
        """Per-question metrics. `bonus` is explained at `scores`."""
        return self.evaluate_many(queries, gold, {"": bonus}, block)[""]

    def evaluate_many(self, queries: np.ndarray, gold: Sequence[Sequence[int]], bonuses: dict, block: int = 32,
                      with_acts: bool = True) -> dict[str, dict]:
        """The same metrics for several bonuses; the expensive matrix product runs once.

        `with_acts=False` leaves the two Act metrics at zero, which halves the time of a settings search."""
        out = {name: {m: np.zeros(len(gold)) for m in METRICS} | {"rank": np.zeros(len(gold), dtype=int)} for name in bonuses}
        gold = [np.unique(np.asarray(g, dtype=int)) for g in gold]
        for at in range(0, len(gold), block):
            base = self.scores(queries[at: at + block])
            for name, bonus in bonuses.items():
                if isinstance(bonus, tuple):
                    bonus = (bonus[0], bonus[1][at: at + block])
                self.fill_metrics(out[name], add_bonus(base, bonus), gold, at, with_acts)
        return out

    def fill_metrics(self, out: dict, scores: np.ndarray, gold: list[np.ndarray], at: int, with_acts: bool = True) -> None:
        """Write the metrics of questions at, at+1, ... from their provision scores."""
        if with_acts:
            act_scores = np.maximum.reduceat(scores[:, self._act_order], self._act_starts, axis=1)
            for i, act_row in enumerate(act_scores, at):
                acts = np.unique(self.acts[gold[i]])
                out["act_hit10"][i] = min((act_row > act_row[a]).sum() + 1 for a in acts) <= 10
                first = np.argsort(-scores[i - at], kind="stable")[:5] if len(self.names) <= 5 else np.argpartition(-scores[i - at], 5)[:5]
                out["act_precision5"][i] = np.isin(self.acts[first], acts).mean()
        for i, row in enumerate(scores, at):
            g = gold[i]
            ranks = np.sort([(row > row[p]).sum() + 1 for p in g])
            for m, cutoff in (("hit1", 1), ("hit10", 10), ("hit100", 100)):
                out[m][i] = ranks[0] <= cutoff
            ideal = sum(1 / math.log2(r + 1) for r in range(1, min(len(g), 10) + 1))
            out["ndcg10"][i] = sum(1 / math.log2(r + 1) for r in ranks if r <= 10) / ideal
            out["recall10"][i] = (ranks <= 10).mean()
            out["rank"][i] = ranks[0]


def add_bonus(scores: np.ndarray, bonus) -> np.ndarray:
    if not isinstance(bonus, tuple):
        return scores + bonus
    rows, values = bonus
    scores = scores.copy()
    scores[:, rows] += values
    return scores


def group_folds(groups: Sequence[str], k: int = 5, seed: int = 0) -> np.ndarray:
    """Fold number per question; questions of one source case always share a fold."""
    names = np.unique(np.asarray(groups))
    order = np.random.default_rng(seed).permutation(len(names))
    fold = dict(zip(names[order], np.arange(len(names)) % k))
    return np.array([fold[g] for g in groups])


@functools.lru_cache(maxsize=4)
def _resamples(clusters: int, draws: int, seed: int) -> list[np.ndarray]:
    """How often each cluster occurs in each bootstrap sample, in blocks of 1,000 samples."""
    rng, blocks = np.random.default_rng(seed), []
    for done in range(0, draws, 1000):
        rows = min(1000, draws - done)
        pick = rng.integers(0, clusters, (rows, clusters)) + clusters * np.arange(rows)[:, None]
        blocks.append(np.bincount(pick.ravel(), minlength=rows * clusters).reshape(rows, clusters).astype(np.uint8))
    return blocks


def cluster_interval(values: np.ndarray, groups: Sequence[str], draws: int = 10_000, seed: int = 0, weights=None) -> dict:
    """Mean and 95% percentile interval, resampling whole source cases. Pass a paired difference to compare systems.

    `values` has one entry per question, or one row of them per training draw. With several
    rows the training draws are resampled as well, so that the interval also covers the luck
    of which training questions were drawn.
    `weights` gives the mean over a subgroup, or over questions that belong to it only in some draws."""
    values = np.atleast_2d(np.asarray(values, dtype=float))
    weights = np.ones(values.shape[1]) if weights is None else np.asarray(weights, dtype=float)
    _, ix = np.unique(np.asarray(groups), return_inverse=True)
    total, size = np.stack([np.bincount(ix, row * weights) for row in values], axis=1), np.bincount(ix, weights)
    by_run = np.concatenate([(block @ total) / (block @ size)[:, None] for block in _resamples(len(size), draws, seed)])
    if len(values) > 1:
        by_run = np.take_along_axis(by_run, np.random.default_rng(seed + 1).integers(0, len(values), by_run.shape), axis=1)
    low, high = np.quantile(by_run.mean(axis=1), [0.025, 0.975])
    return {"mean": round(float(np.average(values.mean(axis=0), weights=weights)), 4), "ci95": [round(float(low), 4), round(float(high), 4)]}
