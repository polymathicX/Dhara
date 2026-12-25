"""Adapt a frozen dense retriever with questions that somebody already answered.

A citizen's question tells a story and rarely names the legal issue, so its vector
lands far from the section that answers it. A few hundred answered questions show
where such stories belong. This module learns that in closed form:

    adapter = AnsweredQuestionAdapter.fit(question_vectors, answers, provision_vectors)
    scores = adapter.transform(new_questions) @ provision_vectors.T
    rows, votes = adapter.votes(new_questions)
    scores[:, rows] += votes

Both steps use the same weights. With training questions Q, ridge strength r and a
similarity k, a new question q gives each training question the weight

    a = k(q, Q) (k(Q, Q) + r I)^-1

1. `transform` moves the question the way similar questions had to be moved to reach
   their answers: unit(q + a (T - Q)), where T holds the unit mean vector of each
   question's answering sections.
2. `votes` adds up the answers of similar questions: vote * max(0, a Y), where Y has a
   one for every section that answered a training question.

The similarity is k(x, y) = exp(-(1 - x.y) / (width * m)), where m is the median of
1 - x.y among the training questions, so one width fits different encoders. With a
small width only close questions count, and a question unlike all of them keeps its own
ranking. That matters: with a linear similarity (`width=None`) and a fixed bonus for
common sections, questions about topics nobody had asked about lost a lot, and a
question about rent was shown a section on wives' maintenance.

The document index is never re-encoded, and fitting 400 questions takes milliseconds on
a CPU. Always report the question-blind baseline (`question_blind_scores`) as well: on
questions people really asked, a fixed list of common sections is already strong.
scripts/100_answered_question_adapter.py measures all of this.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


def unit(x: np.ndarray) -> np.ndarray:
    """Rows scaled to length one; a zero row stays zero."""
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def answer_counts(answers: Sequence[Sequence[int]], n_provisions: int) -> np.ndarray:
    """How many questions each provision answers. A provision counts once per question."""
    counts = np.zeros(n_provisions, dtype=np.float64)
    for provisions in answers:
        counts[np.unique(np.asarray(provisions, dtype=int))] += 1
    return counts


def question_blind_scores(answers: Sequence[Sequence[int]], n_provisions: int) -> np.ndarray:
    """One score per provision that ignores the question: its frequency in the training answers.

    Provisions with equal counts get a fixed pseudo-random order instead of index
    order, so that ties cannot accidentally favour one Act.
    """
    tie_break = np.random.default_rng(0).random(n_provisions) * 1e-6
    return answer_counts(answers, n_provisions) + tie_break


@dataclass(frozen=True)
class AnsweredQuestionAdapter:
    questions: np.ndarray   # (n, d) unit vectors of the answered questions
    shifts: np.ndarray      # (n, d) solved coefficients of the move
    answers: np.ndarray     # (n, m) solved coefficients of the votes
    answered: np.ndarray    # (m,) rows of the provisions that answered at least one question
    scale: float | None     # width * median distance; None means linear similarity
    vote: float

    @classmethod
    def fit(
        cls,
        questions: np.ndarray,
        answers: Sequence[Sequence[int]],
        provisions: np.ndarray,
        ridge: float = 0.1,
        width: float | None = 0.3,
        vote: float = 0.4,
    ) -> "AnsweredQuestionAdapter":
        """`answers[i]` holds the row numbers in `provisions` that answer question i."""
        if len(questions) != len(answers):
            raise ValueError(f"{len(questions)} questions but {len(answers)} answers")
        if ridge <= 0 or (width is not None and width <= 0):
            raise ValueError("ridge and width must be positive")
        if any(len(a) == 0 for a in answers):
            raise ValueError("every training question needs at least one answering provision")
        rows = [np.unique(np.asarray(a, dtype=int)) for a in answers]
        answered = np.unique(np.concatenate(rows))
        q = np.asarray(questions, dtype=np.float64)
        target = unit(np.stack([np.asarray(provisions[a], dtype=np.float64).mean(axis=0) for a in rows]))
        voted = np.zeros((len(q), len(answered)))
        for i, a in enumerate(rows):
            voted[i, np.searchsorted(answered, a)] = 1
        scale = None if width is None else width * median_distance(q)
        solved = np.linalg.solve(similarity(q, q, scale) + ridge * np.eye(len(q)), np.hstack([target - q, voted]))
        shifts, votes = solved[:, : q.shape[1]], solved[:, q.shape[1]:]
        return cls(q.astype(np.float32), shifts.astype(np.float32), votes.astype(np.float32), answered, scale, vote)

    def transform(self, questions: np.ndarray) -> np.ndarray:
        q = np.asarray(questions, dtype=np.float32)
        return unit(q + similarity(q, self.questions, self.scale) @ self.shifts)

    def votes(self, questions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Rows of the answered provisions, and for every question what to add to their scores."""
        q = np.asarray(questions, dtype=np.float32)
        return self.answered, self.vote * np.maximum(0, similarity(q, self.questions, self.scale) @ self.answers)


def similarity(a: np.ndarray, b: np.ndarray, scale: float | None) -> np.ndarray:
    cosine = a @ b.T
    return cosine if scale is None else np.exp((cosine - 1) / scale)


def median_distance(q: np.ndarray, sample: int = 2000) -> float:
    """Median of 1 - cosine over pairs of questions; an even subsample keeps large sets cheap."""
    q = q[:: -(-len(q) // sample)]
    if len(q) < 2:
        return 0.5
    return max(float(1 - np.median((q @ q.T)[np.triu_indices(len(q), 1)])), 1e-6)
