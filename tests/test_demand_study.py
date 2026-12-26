"""Guards of the demand study: the reserved set, the citation review and the matched training pairs."""

import importlib.util
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load(name):
    spec = importlib.util.spec_from_file_location(name.split("_", 1)[1][:-3], SCRIPTS / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def reserved():
    return load("102_score_reserved_articles.py")


@pytest.fixture(scope="module")
def wording():
    return load("101_wording_or_demand.py")


@pytest.fixture(scope="module")
def published():
    return load("107_published_benchmarks.py")


@pytest.fixture(scope="module")
def removal():
    return load("108_same_section_removed.py")


@pytest.fixture(scope="module")
def closeness():
    return load("109_close_questions_removed.py")


ITEMS = [{"item_id": "a", "cited_provision_ids": ["p1", "p2"]}, {"item_id": "b", "cited_provision_ids": ["p3"]}]


def test_finetuning_section_arms_match_and_exclude_cross_fold_copies():
    tune = load("104_finetune_query_encoder.py")
    inputs = [("unpaid salary after dismissal", ["a", "b"]),
              ("unpaid salary after dismissals", ["c"]),
              ("import duty was charged", ["c"]),
              ("the landlord locked the gate", ["d", "e"]),
              ("contract signatures are in dispute", ["a"]),
              ("young worker injured at factory", ["b", "f"]),
              ("electricity bill paid twice", ["g", "h"])]
    probes = [{"question_bn": text, "gold_provision_ids": labels} for text, labels in inputs]
    folds = np.array([0, 1, 1, 1, 1, 1, 1])
    arms, report = tune.section_training_rows(probes, folds, 0, seed=0)
    disjoint, exposed = (arms[name] for name in tune.SECTION_POOLS)
    assert not {0, 1} & set(np.r_[disjoint, exposed])
    assert [len(inputs[i][1]) for i in disjoint] == [len(inputs[i][1]) for i in exposed]
    assert not any({"a", "b"} & set(inputs[i][1]) for i in disjoint)
    assert any({"a", "b"} & set(inputs[i][1]) for i in exposed)
    assert report["test_questions_with_exposed_section"] == 1
    assert report["excluded_near_duplicate_train_questions"] == 1
    json.dumps(report)


def review(**answers):
    return [{"item_id": k.split("__")[0], "provision_id": k.split("__")[1], "same_citation_y_n": v} for k, v in answers.items()]


def test_reserved_part_is_refused_until_the_method_is_locked(reserved):
    with pytest.raises(SystemExit):
        reserved.check_lock({"method_locked": False}, "reserved")
    reserved.check_lock({"method_locked": False}, "development")
    reserved.check_lock({"method_locked": True}, "reserved")


def test_reserved_part_needs_an_answer_for_every_citation(reserved):
    with pytest.raises(SystemExit):
        reserved.reviewed_items(ITEMS, review(a__p1="y", a__p2="n", b__p3=""), require_review=True)


def test_rejected_citations_are_dropped_and_counted(reserved):
    kept, tally = reserved.reviewed_items(ITEMS, review(a__p1="Y", a__p2="n", b__p3="no"), require_review=True)
    assert kept == [{"item_id": "a", "cited_provision_ids": ["p1"]}]
    assert tally == {"confirmed": 1, "rejected": 2, "articles_without_a_confirmed_citation": 1, "unreviewed": 0}


def test_shipped_config_is_still_unlocked_and_points_to_real_parts(reserved):
    import json

    config = json.loads((SCRIPTS.parent / "configs" / "blp_demand_study_v1.json").read_text(encoding="utf-8"))
    items = [json.loads(l) for l in (SCRIPTS.parent / config["confirmatory_set"]["items"]).read_text(encoding="utf-8").splitlines()]
    assert Counter(r["part"] for r in items if r["kind"] == "article")["reserved"] == 100
    reserved_urls = {r["source_url"] for r in items if r["part"] == "reserved"}
    assert not reserved_urls & {r["source_url"] for r in items if r["part"] != "reserved"}
    assert all(not r["qids"] for r in items if r["part"] == "reserved")


def test_public_labels_carry_no_article_text():
    import json

    allowed = {"item_id", "kind", "part", "qids", "source_url", "published_year", "cited_provision_ids", "mentions", "status"}
    path = SCRIPTS.parent / "data" / "processed" / "advocate_citations_v1.jsonl"
    assert all(set(json.loads(l)) == allowed for l in path.read_text(encoding="utf-8").splitlines())


def test_keyword_matched_labels_are_left_out_unless_asked_for(wording):
    rows = [{"question_bn": "a", "label_source": "anchor"}, {"question_bn": "b", "label_source": "topic_signature"}, {"question_bn": "written by an LLM"}]
    assert [r["question_bn"] for r in wording.with_trusted_labels(rows)] == ["a", "written by an LLM"]


def test_matched_sets_have_identical_sections_and_counts(wording):
    rng = np.random.default_rng(0)
    citizen = wording.Side(np.zeros((6, 2)), [[1], [1], [1, 2], [2], [3], [9]])
    synthetic = wording.Side(np.zeros((4, 2)), [[1], [1], [2], [3]])
    kept, sections = wording.pairs_from(citizen, range(6), synthetic, rng)
    assert len(kept) == 5 and 9 not in sections  # section 9 has no synthetic question
    picked = synthetic.least_used(sections, rng)
    assert all(g in synthetic.labels[row] for g, row in zip(sections, picked))
    assert all(g in citizen.labels[row] for g, row in zip(sections, kept))
    # A synthetic question is repeated only after every other one for that section was used.
    of_section_1 = Counter(row for row, g in zip(picked, sections) if g == 1)
    assert max(of_section_1.values()) - min(of_section_1.get(r, 0) for r in (0, 1)) <= 1


def test_flat_demand_uses_each_section_once(wording):
    citizen = wording.Side(np.zeros((5, 2)), [[1], [1], [1], [2], [2, 3]])
    kept, sections = wording.pairs_from(citizen, range(5), citizen, np.random.default_rng(1), once=True)
    assert len(sections) == len(set(sections))


def test_effects_split_the_four_cells_into_sections_and_wording(wording):
    # Asking about the right sections adds 0.3 and citizen wording adds 0.1, whatever the other factor is.
    cells = [np.full((2, 5), x) for x in (0.8, 0.7, 0.5, 0.4)]
    got = {name: float(x.mean()) for name, x in wording.effects(*cells).items()}
    assert got["demand"] == pytest.approx(0.3) and got["wording"] == pytest.approx(0.1) and got["demand_minus_wording"] == pytest.approx(0.2)
    assert got["wording_under_natural_demand"] == pytest.approx(0.1) and got["demand_in_synthetic_wording"] == pytest.approx(0.3)


def test_settings_are_chosen_by_the_mean_over_validation_draws(wording):
    draw = lambda a, b: {(0.2, 0.0): {"ndcg10": np.array([a, a])}, (None, 0.4): {"ndcg10": np.array([b, b])}}
    assert wording.best([draw(0.9, 0.5), draw(0.1, 0.7)]) == (None, 0.4)


def test_ranking_metrics_on_a_ranking_worked_out_by_hand(published):
    # Relevant items stand at ranks 2, 4 and 7 of seven.
    scores, names = np.array([[9.0, 8, 7, 6, 5, 4, 3]]), ("R@2", "R@5", "MAP", "MRP", "MRR@1", "MRR@10")
    got = {name: float(v[0]) for name, v in published.ranking_metrics(scores, [np.array([1, 3, 6])], names).items()}
    assert got == pytest.approx({"R@2": 1 / 3, "R@5": 2 / 3, "MAP": (1 / 2 + 2 / 4 + 3 / 7) / 3, "MRP": 1 / 3, "MRR@1": 0, "MRR@10": 1 / 2})


def test_leaving_out_questions_equals_a_new_fit_without_them(removal):
    from dhara.adapter import similarity, unit

    rng = np.random.default_rng(0)
    q, new, answers = unit(rng.normal(size=(30, 6))), unit(rng.normal(size=6)), rng.normal(size=(30, 4))
    inverse, k = np.linalg.inv(similarity(q, q, 0.3) + 0.1 * np.eye(30)), similarity(new[None], q, 0.3)[0]
    gone = np.array([2, 11, 12, 29])
    keep = np.setdiff1d(np.arange(30), gone)
    refit = k[keep] @ np.linalg.solve(similarity(q[keep], q[keep], 0.3) + 0.1 * np.eye(len(keep)), answers[keep])
    weights = removal.weights_without(inverse, k, gone)
    assert weights[gone].tolist() == [0, 0, 0, 0]
    assert weights @ answers == pytest.approx(refit)


def test_text_overlap_counts_shared_five_character_pieces(closeness):
    # "abcdef" and "abcdeg" share one of three pieces; Bangla letters count like any others.
    got = closeness.text_overlap(["abcdef", "ভাড়াটিয়া"], ["ABCDEF", "abcdeg", "ভাড়াটিয়া", "xyzxyz"])
    assert got == pytest.approx(np.array([[1, 1 / 3, 0, 0], [0, 0, 1, 0]]))


def test_close_questions_are_picked_by_overlap_or_by_vector(closeness):
    overlap, cosine = np.array([[0.6, 0.25, 0.0, 0.1, 0.0, 0.0]]), np.array([[0.1, 0.9, 0.8, 0.7, 0.6, 0.5]])
    picked = {name: np.flatnonzero(gone[0]).tolist() for name, gone in closeness.to_remove(overlap, cosine).items()}
    assert picked == {"all": [], "overlap_0.5": [0], "overlap_0.3": [0], "overlap_0.2": [0, 1], "closest_1": [1], "closest_5": [1, 2, 3, 4, 5]}


def test_table_paths_can_ask_for_the_smallest_entry():
    tables = load("106_demand_tables.py")
    run = {"results": {"x": {"a": {"hit": {"mean": 0.3, "ci95": [0.2, 0.4]}}, "b": {"hit": {"mean": 0.1, "ci95": [0, 0.2]}}}}}
    assert tables.pick(run, "x > a > hit") == {"mean": 0.3, "ci95": [0.2, 0.4]}
    assert tables.pick(run, "min: x > * > hit") == {"mean": 0.1, "ci95": []}
    assert tables.pick(run, "positive: x > * > hit") == {"mean": 2, "ci95": []}


def test_power_of_the_sign_flip_test():
    score = load("102_score_reserved_articles.py")
    differences = np.array([1.0, 0, 0, 0, -1, 1, 0, 0])
    assert score.power(differences + 1, 20, studies=50) == 1
    assert score.power(differences, 40, gain=0.0, studies=400) < 0.12
