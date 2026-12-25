import numpy as np
import pytest

from dhara.adapter import AnsweredQuestionAdapter, answer_counts, question_blind_scores, unit


def toy(n=60, d=32, provisions=12, seed=0):
    """Questions are their section's vector pushed off by one shared 'story' direction plus noise."""
    rng = np.random.default_rng(seed)
    sections = unit(rng.normal(size=(provisions, d))).astype(np.float32)
    story = unit(rng.normal(size=d))
    gold = rng.integers(0, provisions, n)
    questions = unit(sections[gold] + 2.0 * story + 0.25 * rng.normal(size=(n, d)))
    return questions.astype(np.float32), [[int(g)] for g in gold], sections


def top1(questions, answers, sections, votes=None):
    scores = questions @ sections.T
    if votes is not None:
        scores[:, votes[0]] += votes[1]
    return np.mean([r in a for r, a in zip(scores.argmax(axis=1), answers)])


def test_moving_the_question_helps_unseen_questions_and_votes_help_more():
    q, answers, sections = toy(n=120)
    adapter = AnsweredQuestionAdapter.fit(q[:80], answers[:80], sections)
    plain, moved = top1(q[80:], answers[80:], sections), adapter.transform(q[80:])
    assert top1(moved, answers[80:], sections) > plain + 0.1
    assert top1(moved, answers[80:], sections, adapter.votes(q[80:])) >= top1(moved, answers[80:], sections)


def test_linear_similarity_matches_the_primal_ridge_solution():
    q, answers, sections = toy()
    ridge = 0.7
    adapter = AnsweredQuestionAdapter.fit(q, answers, sections, ridge=ridge, width=None)
    target = unit(np.stack([sections[a].mean(axis=0) for a in answers]))
    primal = np.linalg.solve(q.T @ q + ridge * np.eye(q.shape[1]), q.T @ (target - q))
    np.testing.assert_allclose(adapter.transform(q[:5]), unit(q[:5] + q[:5] @ primal), atol=1e-4)


def test_formula_of_move_and_votes():
    q, answers, sections = toy(n=20)
    adapter = AnsweredQuestionAdapter.fit(q, answers, sections, ridge=0.3, width=0.5, vote=0.7)
    q64 = q.astype(np.float64)
    cosine = q64 @ q64.T
    scale = 0.5 * np.median(1 - cosine[np.triu_indices(20, 1)])
    similar = np.exp((cosine - 1) / scale)
    weights = similar[:3] @ np.linalg.inv(similar + 0.3 * np.eye(20))
    target = unit(np.stack([sections[a].mean(axis=0) for a in answers]))
    np.testing.assert_allclose(adapter.transform(q[:3]), unit(q64[:3] + weights @ (target - q64)), atol=1e-4)
    asked = np.zeros((20, len(sections)))
    asked[np.arange(20), [a[0] for a in answers]] = 1
    columns, votes = adapter.votes(q[:3])
    assert columns.tolist() == sorted({a[0] for a in answers})
    np.testing.assert_allclose(votes, 0.7 * np.maximum(0, weights @ asked)[:, columns], atol=1e-4)


def test_a_narrow_width_leaves_a_question_unlike_all_others_alone():
    q, answers, sections = toy(n=10, d=64)
    stranger = np.linalg.svd(q, full_matrices=True)[2][-1:].astype(np.float32)  # orthogonal to every training question
    adapter = AnsweredQuestionAdapter.fit(q, answers, sections, width=0.2)
    assert float((adapter.transform(stranger) @ stranger.T)[0, 0]) > 0.99
    assert adapter.votes(stranger)[1].max() < 0.01 < adapter.votes(q[:1])[1].max()


def test_one_answered_question_is_enough_to_fit():
    q, answers, sections = toy(n=1)
    adapter = AnsweredQuestionAdapter.fit(q, answers, sections)
    assert top1(adapter.transform(q), answers, sections) == 1


def test_a_section_counts_once_per_question():
    assert answer_counts([[0, 0], [0, 2]], 4).tolist() == [2, 0, 1, 0]


def test_question_blind_scores_follow_frequency_and_break_ties_reproducibly():
    scores = question_blind_scores([[3], [3], [1]], 5)
    assert np.argsort(-scores)[:2].tolist() == [3, 1]
    np.testing.assert_array_equal(scores, question_blind_scores([[3], [3], [1]], 5))


@pytest.mark.parametrize("kwargs,answers", [({"ridge": 0.0}, [[0], [1]]), ({"width": 0.0}, [[0], [1]]), ({}, [[0]]), ({}, [[0], []])])
def test_rejects_bad_input(kwargs, answers):
    with pytest.raises(ValueError):
        AnsweredQuestionAdapter.fit(np.eye(2, 4, dtype=np.float32), answers, np.eye(4, dtype=np.float32), **kwargs)
