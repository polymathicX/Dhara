"""The fast scorer must agree with the canonical one in scripts/78_unified_benchmark.py."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from dhara.adapter import unit
from dhara.provision_eval import ProvisionIndex, cluster_interval, group_folds


@pytest.fixture(scope="module")
def bench():
    path = Path(__file__).resolve().parents[1] / "scripts" / "78_unified_benchmark.py"
    spec = importlib.util.spec_from_file_location("benchmark", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def toy():
    rng = np.random.default_rng(3)
    provision = [f"a{i % 7}_s{i % 40:02d}" for i in range(300)]  # 300 chunks, shuffled over provisions
    act = [p.split("_")[0] for p in provision]
    vectors = unit(rng.normal(size=(300, 24))).astype(np.float32)
    language = ["english" if a in ("a1", "a2") else "bengali" for a in act]
    index = ProvisionIndex.from_chunks(vectors, provision, act, language)
    queries = unit(rng.normal(size=(25, 24))).astype(np.float32)
    gold = [rng.choice(len(index.names), size=rng.integers(1, 4), replace=False) for _ in range(25)]
    return vectors, provision, act, index, queries, gold


def test_matches_the_canonical_scorer(bench, toy):
    vectors, provision, act, index, queries, gold = toy
    ours = index.evaluate(queries, gold, block=7)
    act_of = dict(zip(provision, act))
    for i, q in enumerate(queries):
        ranked = list(bench.dedup(provision[c] for c in np.argsort(-(vectors @ q), kind="stable")))
        names = {index.names[g] for g in gold[i]}
        rank = bench.first_rank(ranked, names)
        assert ours["rank"][i] == rank
        assert ours["hit10"][i] == (rank <= 10)
        assert ours["ndcg10"][i] == pytest.approx(bench.ndcg_at(ranked, names))
        assert ours["recall10"][i] == pytest.approx(len(names & set(ranked[:10])) / len(names))
        acts = list(bench.dedup(act_of[p] for p in ranked))
        relevant = {act_of[n] for n in names}
        assert ours["act_hit10"][i] == (bench.first_rank(acts, relevant) <= 10)
        assert ours["act_precision5"][i] == pytest.approx(np.mean([act_of[p] in relevant for p in ranked[:5]]))


def test_groups_chunks_and_languages(toy):
    vectors, provision, act, index, _, _ = toy
    p = index.position["a1_s01"]
    rows = [i for i, name in enumerate(provision) if name == "a1_s01"]
    np.testing.assert_allclose(index.centroids()[p], unit(vectors[rows].mean(axis=0)), atol=1e-6)
    assert index.english[p] and not index.english[index.position["a3_s03"]]


def test_bonus_can_lift_a_provision_to_the_top(toy):
    *_, index, queries, _ = toy
    bonus = np.zeros(len(index.names))
    bonus[5] = 10
    assert (index.evaluate(queries, [[5]] * len(queries), bonus)["rank"] == 1).all()


def test_votes_are_added_per_question_and_only_to_their_provisions(toy):
    *_, index, queries, gold = toy
    rng = np.random.default_rng(2)
    rows, votes = np.array([3, 8, 20]), rng.random((len(queries), 3))
    dense = np.zeros((len(queries), len(index.names)))
    dense[:, rows] = votes
    np.testing.assert_allclose(index.scores(queries, (rows, votes)), index.scores(queries) + dense, atol=1e-6)
    whole = index.evaluate(queries, gold, (rows, votes), block=7)  # blocks must not mix up the questions
    for i in range(len(queries)):
        alone = index.evaluate(queries[i: i + 1], gold[i: i + 1], dense[i])
        assert all(whole[metric][i] == alone[metric][0] for metric in whole)


def test_several_bonuses_in_one_pass_equal_separate_runs(toy):
    *_, index, queries, gold = toy
    bonuses = {"none": 0.0, "random": np.random.default_rng(1).random(len(index.names))}
    together = index.evaluate_many(queries, gold, bonuses)
    for name, bonus in bonuses.items():
        for metric, values in index.evaluate(queries, gold, bonus).items():
            np.testing.assert_array_equal(together[name][metric], values)


def test_folds_never_split_a_case():
    groups = [f"case{i // 3}" for i in range(60)]
    fold = group_folds(groups)
    assert all(len({fold[i] for i, g in enumerate(groups) if g == name}) == 1 for name in set(groups))
    assert sorted(np.bincount(fold)) == [12] * 5


def test_interval_resamples_cases_not_questions():
    # Ten identical questions in each of 6 cases carry six observations, not sixty.
    values = np.repeat([0, 0, 0, 1, 1, 1], 10).astype(float)
    by_case = cluster_interval(values, np.repeat(np.arange(6), 10))
    by_question = cluster_interval(values, np.arange(60))
    width = lambda r: r["ci95"][1] - r["ci95"][0]
    assert by_case["mean"] == 0.5 and width(by_case) > 2 * width(by_question)


def test_weighted_interval_equals_the_interval_of_the_subgroup():
    rng = np.random.default_rng(0)
    values, groups = rng.random(200), [str(i // 2) for i in range(200)]
    keep = np.array([i < 100 for i in range(200)])
    whole = cluster_interval(values, groups, weights=keep)
    assert whole["mean"] == cluster_interval(values[keep], groups[:100])["mean"]
    assert np.allclose(whole["ci95"], cluster_interval(values[keep], groups[:100])["ci95"], atol=0.02)
    assert cluster_interval(values, groups) == cluster_interval(values, groups, weights=np.ones(200))


def test_interval_with_several_training_draws():
    rng = np.random.default_rng(0)
    values, groups = rng.random(200), [str(i // 2) for i in range(200)]
    same = cluster_interval(np.tile(values, (5, 1)), groups)
    assert same == cluster_interval(values, groups)  # identical draws add no uncertainty
    shifted = cluster_interval(values + np.array([-0.2, -0.1, 0.0, 0.1, 0.2])[:, None], groups)
    width = lambda r: r["ci95"][1] - r["ci95"][0]
    assert shifted["mean"] == same["mean"] and width(shifted) > 1.5 * width(same)
