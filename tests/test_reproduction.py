"""The scripts that check the demand study must themselves be right."""

import importlib.util
from itertools import product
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
def reruns():
    return load("110_compare_reruns.py")


@pytest.fixture(scope="module")
def independent():
    return load("111_independent_recompute.py")


@pytest.fixture(scope="module")
def audit():
    return load("112_audit_demand_method.py")


def test_differences_finds_changed_missing_and_unequal_entries(reruns):
    frozen = {"a": {"mean": 0.5, "ci95": [0.4, 0.6]}, "b": 1, "name": "x", "only_here": 3}
    rerun = {"a": {"mean": 0.502, "ci95": [0.4, 0.6]}, "b": 1, "name": "y"}
    count, found = reruns.differences(frozen, rerun)
    assert count == 4
    assert {f["path"].strip(" >"): f.get("difference", f.get("problem")) for f in found} == {"a > mean": 0.002, "only_here": "only in one run", "name": "not equal"}
    summary = reruns.summarize(count, found, 0.001)
    assert (summary["different_at_all"], summary["above_tolerance"], summary["not_comparable"]) == (1, 1, 2)
    moved = reruns.summarize(*reruns.differences({"a_rank": 3098, "b_rank": 10}, {"a_rank": 3099, "b_rank": 11}), 0.001)
    assert (moved["different_at_all"], moved["ranks_that_moved"], moved["ranks_that_crossed_a_cutoff"]) == (0, 2, 1)


def test_every_number_of_section_two_is_really_printed_there(reruns):
    text = reruns.PLAN.read_text(encoding="utf-8").replace("**", "")
    assert [quote for quote in (reruns.printed_text(style, values) for _, _, style, values in reruns.section_two()) if quote not in text] == []


def test_wording_can_be_worth_more_with_the_asked_sections():
    followup = load("114_audit_followup.py")
    cell = lambda citizen, synthetic: {"citizen": np.full((2, 4), citizen), "synthetic": np.full((2, 4), synthetic)}
    got = {k: float(x.mean()) for k, x in followup.interaction(cell(0.8, 0.5), cell(0.4, 0.3)).items()}
    assert got == pytest.approx({"wording_with_the_asked_sections": 0.3, "wording_with_other_sections": 0.1, "difference": 0.2})


def test_exact_sign_flip_p_equals_enumeration(independent):
    d = np.array([1.0, 0.5, 0.5, -0.5, 0.0, 1.0, -1.0, 0.5])
    sums = np.array([np.dot(signs, d) for signs in product((-1, 1), repeat=len(d))])
    assert independent.exact_sign_flip_p(d) == pytest.approx((np.abs(sums) >= abs(d.sum()) - 1e-12).mean())


def test_the_independent_adapter_gives_the_scores_of_the_project_adapter(independent):
    from dhara.adapter import AnsweredQuestionAdapter, unit

    rng = np.random.default_rng(0)
    questions, sections, query = unit(rng.normal(size=(40, 8))), unit(rng.normal(size=(15, 8))), unit(rng.normal(size=8))
    answers = [sorted(rng.choice(12, size=rng.integers(1, 4), replace=False).tolist()) for _ in range(40)]
    ours = AnsweredQuestionAdapter.fit(questions, answers, sections, 0.1, 0.3, 0.4)
    rows, votes = ours.votes(query[None])
    moved = (ours.transform(query[None]) @ sections.T)[0]
    voted = moved.copy()
    voted[rows] += votes[0]
    plain, both = independent.KernelAdapter(questions, answers, sections, 0.1, 0.3, 0.4).scores(query, lambda q: sections @ q)
    assert plain == pytest.approx(moved, abs=1e-5) and both == pytest.approx(voted, abs=1e-5)


def test_distinct_pairs_use_no_question_twice_and_keep_the_labels(audit):
    wording = load("101_wording_or_demand.py")
    citizen = wording.Side(np.zeros((7, 2)), [[1], [1], [1, 2], [2], [3], [9], [2, 3]])
    synthetic = wording.Side(np.zeros((5, 2)), [[1], [1, 2], [2], [3], [3]])
    for seed in range(20):
        rows, sections, others = audit.distinct_pairs(citizen, range(7), synthetic, np.random.default_rng(seed), 100)
        assert len(rows) == len(sections) == len(others) >= 4
        assert len(set(rows)) == len(rows) and len(set(others)) == len(others)
        assert all(g in citizen.labels[r] and g in synthetic.labels[o] for r, g, o in zip(rows, sections, others))


def test_containment_sees_a_short_question_inside_a_long_one(audit):
    close = load("109_close_questions_removed.py")
    short, long = "can my landlord evict me", "hello, i have a problem and would like to know: can my landlord evict me while i am abroad for work?"
    assert audit.containment([short], [long])[0, 0] == 1
    assert close.text_overlap([short], [long])[0, 0] < 0.3


def test_agreement_sample_hides_the_first_readers_answers():
    sheet = load("113_citation_agreement.py")
    rows = [{"part": part, "item_id": f"{part}{i}", "provision_id": "p", "printed_text": "t", "matched_act": "a", "matched_section": "1", "same_citation_y_n": "n", "note": "secret"}
            for part in ("reserved", "legacy", "development") for i in range(40)]
    got = sheet.draw(rows)
    assert [r["part"] for r in got] == ["reserved"] * 30 + ["legacy"] * 30 and len({r["item_id"] for r in got}) == 60
    assert all(r["same_citation_y_n"] == "" and r["note"] == "" for r in got) and got == sheet.draw(rows)


def test_agreement_on_a_table_worked_out_by_hand():
    sheet = load("113_citation_agreement.py")
    make = lambda answers: [{"item_id": str(i), "provision_id": "p", "same_citation_y_n": a} for i, a in enumerate(answers)]
    got = sheet.agreement(make(["y"] * 6 + ["n"] * 4), make(["Y"] * 5 + ["no"] * 5))
    assert (got["agree"], got["agreement"], got["cohen_kappa"]) == (9, 0.9, 0.8)  # chance agreement is 0.5
    assert got["disagreements"] == [{"item_id": "5", "provision_id": "p", "first_reader": "y", "second_reader": "n"}]
    with pytest.raises(SystemExit):
        sheet.agreement(make(["y", ""]), make(["y", "y"]))


def test_equal_scores_share_a_place_in_our_metrics_and_can_push_ndcg_above_one(audit):
    """Documents a property of fill_metrics that the audit measures. Two relevant sections with equal scores both get rank 1."""
    row, relevant = np.array([0.9, 0.9, 0.5, 0.1]), np.array([0, 1])
    shared, once = audit.ranks_both_ways(row, relevant)
    assert shared.tolist() == [1, 1] and once.tolist() == [1, 2]
    assert audit.ndcg10(shared) > 1 and audit.ndcg10(once) == pytest.approx(1)
    shared, once = audit.ranks_both_ways(np.array([0.9, 0.9, 0.5]), np.array([0]))
    assert shared.tolist() == [1] and once.tolist() == [2]
