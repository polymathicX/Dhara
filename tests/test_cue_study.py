"""The guards and statistics of scripts/97_run_cue_study.py. No model needed."""

import importlib.util
import json
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


study = load("cue_study", "97_run_cue_study.py")
pilot = load("shape_pilot", "94_question_shape_pilot.py")
CONFIG = json.loads((ROOT / "configs/blp_cue_study_v2.json").read_text(encoding="utf-8"))


def names_identifier(text):
    return bool(pilot.ACT.search(text) or pilot.SECTION.search(text))


def row(condition="C1", question="আমার বেতন দেয়নি। কী করব?", **changes):
    return {"item_id": "x", "condition": condition, "question": question, "gold_provision_ids": ["p1"],
            "cluster_id": "p1", "partition": "development", "review_status": "reviewed", **changes}


def check(rows, config=CONFIG, partition="development", allow_draft=False):
    return study.validate(rows, config, partition, allow_draft, names_identifier)


def test_valid_rows_pass_and_rejected_rows_are_dropped():
    assert len(check([row(), row("C3"), row("C2", review_status="rejected")])) == 2


@pytest.mark.parametrize("rows, message", [
    ([row(question="দণ্ডবিধি অনুযায়ী কী হবে?")], "names an Act or section"),
    ([row(question="১০৩ ধারা কী বলে?")], "names an Act or section"),
    ([row(), row()], "duplicate"),
    ([row(), row("C3", gold_provision_ids=["p2"])], "designated provisions differ"),
    ([row(review_status="draft")], "not reviewed"),
    ([row("V9")], "unknown condition"),
])
def test_bad_rows_are_refused(rows, message):
    with pytest.raises(ValueError, match=message):
        check(rows)


def test_evaluation_partition_needs_a_locked_method():
    held = [row(partition="future_evaluation")]
    with pytest.raises(ValueError, match="reserved"):
        check(held, partition="future_evaluation")
    assert check(held, {**CONFIG, "method_locked": True}, "future_evaluation")


def test_paired_uses_only_items_with_both_conditions():
    scores = {"a": {"C1": {"m": 0.0}, "C3": {"m": 1.0}}, "b": {"C1": {"m": 0.0}, "C3": {"m": 0.5}}, "c": {"C1": {"m": 1.0}}}
    result = study.paired(scores, {"a": "a", "b": "b", "c": "c"}, "C3", "C1", "m", pilot.cluster_bootstrap)
    assert (result["n"], result["delta"], result["wins"], result["losses"]) == (2, 0.75, 2, 0)


def test_sign_flip_and_holm():
    scores = {str(i): {"C1": {"m": 0.0}, "C3": {"m": 1.0}} for i in range(12)}
    clusters = {i: i for i in scores}
    assert study.sign_flip_p(scores, clusters, "C3", "C1", "m") < 0.01
    # one cluster holding every item is one observation, so it can never be significant
    assert study.sign_flip_p(scores, dict.fromkeys(scores, "same"), "C3", "C1", "m") == 1.0
    assert study.holm({"a": 0.01, "b": 0.04}) == {"a": 0.02, "b": 0.04}
    assert study.holm({"a": 0.03, "b": 0.04}) == {"a": 0.06, "b": 0.06}


def test_line_breaks_do_not_split_sentences_differently():
    assert pilot.sentences("এক। দুই? তিন!") == ["এক।", "দুই?", "তিন!"]
