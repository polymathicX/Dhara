"""The citation resolver decides evaluation labels, so its refusals matter as much as its matches."""

import pytest

from dhara.citations import CitationResolver

SECTIONS = {
    "criminal_procedure_11": {"19": "pc_19", "406": "pc_406", "420": "pc_420"},
    "criminal_procedure_75": {"561": "crpc_561", "561A": "crpc_561A"},
    "land_232": {"24": "nat_24"},
    "land_241": {"24": "sat_24", "96": "sat_96"},
    "women_children_1256": {"3": "dowry_3", "4": "dowry_4"},
    "women_children_835": {"9A": "nsn_9ka", "11": "nsn_11"},
    "family_305": {"7": "mflo_7"},
}
YEARS = {"women_children_1256": 2018, "land_241": 1950, "land_232": 1949, "criminal_procedure_11": 1860}


@pytest.fixture(scope="module")
def resolver():
    return CitationResolver(SECTIONS, YEARS)


def labels(resolver, text, **kwargs):
    return [c.provision_id for c in resolver.resolve(text, **kwargs) if c.explicit]


@pytest.mark.parametrize("text,expected", [
    ("দণ্ডবিধির ৪২০ ধারায় মামলা করা যায়।", ["pc_420"]),
    ("দন্ডবিধি, ১৮৬০ এর ধারা ৪০৬ ও ৪২০ অনুযায়ী।", ["pc_406", "pc_420"]),
    ("ফৌজদারী কার্যবিধির ৫৬১ (এ) ধারামতে বাতিল।", ["crpc_561A"]),
    ("নারী ও শিশু নির্যাতন দমন আইনের ৯(ক) ও ১১ ধারা", ["nsn_11"]),
    ("নারী ও শিশু নির্যাতন দমন আইনের ৯ক ধারা", ["nsn_9ka"]),
    ("দণ্ডবিধির ১৯(৩) উপ-ধারায় আছে।", ["pc_19"]),
])
def test_reads_printed_citations(resolver, text, expected):
    assert labels(resolver, text) == expected


def test_specific_act_name_wins_over_the_name_inside_it(resolver):
    assert labels(resolver, "অ-কৃষি প্রজাস্বত্ব আইন, ১৯৪৯ এর ২৪ ধারা") == ["nat_24"]
    assert labels(resolver, "রাষ্ট্রীয় অধিগ্রহণ ও প্রজাস্বত্ব আইনের ৯৬ ধারা") == ["sat_96"]


def test_repealed_act_of_the_same_name_is_refused(resolver):
    # Section numbers changed in 2018, so the 1980 citation must not become a label.
    assert labels(resolver, "যৌতুক নিরোধ আইন, ১৯৮০-এর ধারা ৪") == []
    assert labels(resolver, "যৌতুক নিরোধ আইনের ৪ ধারা", published=2015) == []
    assert labels(resolver, "যৌতুক নিরোধ আইনের ৪ ধারা", published=2019) == ["dowry_4"]


def test_back_reference_is_resolved_but_not_used_as_a_label(resolver):
    found = resolver.resolve("মুসলিম পারিবারিক আইন আছে। এই আইনের ৭ ধারা দেখুন।")
    assert [(c.provision_id, c.explicit) for c in found] == [("mflo_7", False)]


def test_unknown_act_blocks_an_earlier_one(resolver):
    text = "দণ্ডবিধি আছে। ওষুধ নিয়ন্ত্রণ আইন ২০১৮ এর ৪২০ ধারা।"
    assert [c.provision_id for c in resolver.resolve(text)] == [None]


def test_sub_section_year_and_bare_numbers_are_not_sections(resolver):
    assert labels(resolver, "দণ্ডবিধির ৪২০ ধারার উপধারা ১৯") == ["pc_420"]
    assert labels(resolver, "দণ্ডবিধি ১৮৬০ সালের আইন, ৪২০ টাকা জরিমানা") == []
    assert [c.provision_id for c in resolver.resolve("৪২০ ধারা")] == [None]
