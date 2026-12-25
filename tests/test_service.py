"""The served path with and without the optional answered-question adapter. No model is loaded."""

import numpy as np
import pytest

from dhara.schema import Chunk
from dhara.service import Dhara


def chunk(number: int, risk: str = "low") -> Chunk:
    fields = {name: "" for name in Chunk.__dataclass_fields__}
    return Chunk(**fields | {"chunk_id": f"c{number}", "provision_id": f"p{number}", "act_title_bn": "আইন", "provision_no_bn": str(number),
                             "text_bn": "ক", "text_raw": "ক", "risk_tier": risk})


class FakeModel:
    """Looks questions up in a table instead of encoding them."""

    def __init__(self, table):
        self.table = table

    def encode(self, texts, **_):
        return np.array([self.table[t] for t in texts], dtype=np.float32)


@pytest.fixture
def dhara():
    """12 provisions on 12 axes. A story points at axis 0; its answer is provision 7, on another axis."""
    eye = np.eye(12, dtype=np.float32)
    story = 0.8 * eye[0] + 0.5 * eye[1] + 0.33 * eye[11]
    table = {"old story": story, "new story": story + 0.1 * eye[2], "other topic": eye[4] + 0.5 * eye[5] + 0.4 * eye[6] + 0.3 * eye[8] + 0.2 * eye[9]}
    table = {k: v / np.linalg.norm(v) for k, v in table.items()}
    chunks = {f"c{i}": chunk(i, "high" if i == 7 else "low") for i in range(12)}
    return Dhara(FakeModel(table), eye, list(chunks), chunks, {}, {"default": 0.5, "high": 0.9})


ANSWERED = [{"question_bn": "old story", "gold_provision_ids": ["p7"]}]


def test_default_ranks_by_similarity_alone(dhara):
    answer = dhara.search("new story", k=3)
    assert [h.provision_id for h in answer.hits] == ["p0", "p1", "p11"]
    assert not any(h.from_answered for h in answer.hits)


def test_an_answered_question_brings_its_section_to_a_similar_question(dhara):
    dhara.learn(ANSWERED)
    hits = dhara.search("new story", k=3, show_all=True).hits
    assert hits[0].provision_id == "p7"
    plain = {"p0", "p1", "p11"}  # see the test above
    assert all(h.from_answered == (h.provision_id not in plain) for h in hits)


def test_a_question_unlike_every_answered_one_keeps_its_results(dhara):
    plain = [h.provision_id for h in dhara.search("other topic", k=5).hits]
    dhara.learn(ANSWERED)
    after = dhara.search("other topic", k=5)
    assert [h.provision_id for h in after.hits] == plain == ["p4", "p5", "p6", "p8", "p9"]
    assert not after.legal_aid_referral and not any(h.from_answered for h in after.hits)


@pytest.mark.parametrize("k", (1, 4, 10))
def test_every_result_is_another_provision_even_if_one_has_many_chunks(dhara, k):
    dhara.learn(ANSWERED)
    pieces = [f"c7_{i}" for i in range(200)]  # provision 7 now has 201 chunks, all lifted by the same votes
    dhara.chunks |= {name: dhara.chunks["c7"] for name in pieces}
    dhara.chunk_ids += pieces
    dhara.C = np.vstack([dhara.C, np.repeat(dhara.C[7:8], 200, axis=0)])
    dhara.provision_of_row = np.r_[dhara.provision_of_row, np.full(200, 7)]
    got = [h.provision_id for h in dhara.search("new story", k=k, show_all=True).hits]
    assert len(got) == k == len(set(got)) and got[0] == "p7"


def test_the_adapter_never_changes_the_confidence_score(dhara):
    before = dhara.search("new story", k=5).top_score
    dhara.learn(ANSWERED)
    after = dhara.search("new story", k=5, show_all=True)
    assert after.top_score == before
    # Provision 7 is high risk, so its appearance raises the bar and shows the referral.
    assert after.legal_aid_referral and after.threshold == 0.9 and after.abstained


def test_question_vectors_are_encoded_once_per_model_and_question_set(dhara, tmp_path):
    encoded = []
    encode = dhara.model.encode
    dhara.model.encode = lambda texts, **options: encoded.append(list(texts)) or encode(texts, **options)
    dhara.learn(ANSWERED, cache=tmp_path)
    dhara.learn(ANSWERED, cache=tmp_path)
    assert encoded == [["old story"]]
    assert dhara.search("new story", k=4, show_all=True).hits[0].provision_id == "p7"

    dhara.learn([{"question_bn": "other topic", "gold_provision_ids": ["p7"]}], cache=tmp_path)
    dhara.manifest = {"checkpoint": "another model"}
    dhara.learn(ANSWERED, cache=tmp_path)
    assert encoded[-2:] == [["other topic"], ["old story"]]
