"""Find the statute sections that a published legal article cites.

Bangladeshi advocates who answer readers in newspapers usually name the section
they rely on ("দণ্ডবিধির ৪২০ ধারা"). Those citations are relevance labels that
nobody in this project had to judge. This module turns them into provision IDs of
the frozen corpus by string matching alone:

    resolver = CitationResolver.from_corpus(Path("data/processed/corpus_v1.jsonl"))
    resolver.resolve("দণ্ডবিধির ৪২০ ধারায় মামলা করতে পারেন।")

It never infers a section from the meaning of a text. A number whose Act cannot be
found is reported as unresolved, and so is a section that is not in the corpus.

The Act is the last one named earlier in the same sentence, else one named directly
after the number, else the last Act named before it ("এই আইনের ১০ ধারা"). The
`how` field records which rule fired, because the last rule is the least certain.

Several Acts replaced an older one under the same name with new section numbers
(Dowry Prohibition Act 1980 and 2018, Family Courts Ordinance 1985 and Act 2023).
A citation therefore resolves only if any year printed after the name is the year of
the Act in the corpus, and if the article is not older than that Act.
"""

from __future__ import annotations

import json
import pathlib
import re
import unicodedata
from dataclasses import dataclass

# One-to-one spelling folds, so character offsets survive. They cover the common
# variants দণ্ডবিধি/দন্ডবিধি, ফৌজদারি/ফৌজদারী and দুষ্ট/দুস্ট.
_FOLD = str.maketrans({"ণ": "ন", "ী": "ি", "ূ": "ু", "ষ": "স", "শ": "স"})
_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
# Section 9ক of a Bangla Act is stored as 9ক, section 65B of an English one as 65B.
_SUFFIX = dict(zip("কখগঘঙচছজঝ", "ABCDEFGHI"))
# English letters spelled in Bangla: "৫৬১(এ)" is section 561A if the Act has one.
_SPELLED = re.compile(r"^(\d+)\s*\(\s*(এ|বি|সি|ডি)\s*\)")
_SPELLED_LETTER = {"এ": "A", "বি": "B", "সি": "C", "ডি": "D"}


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text).replace("\u200c", "").replace("\u200d", "")


def _fold(text: str) -> str:
    return _nfc(text).translate(_FOLD)


# Act names as advocates write them, most specific first. The value is the Act ID in
# corpus_v1. `None` marks an Act that is not in the frozen corpus (repealed, or
# never collected); naming it must stop a later number from attaching to an older Act.
_ACT = r"(?:আইন|(?:অ্যা|এ্যা|এ)ক্ট|অধ্যাদেস|অর্ডিন্যান্স)"
ACT_NAMES: list[tuple[str, str | None]] = [
    (r"দন্ড\s*বিধি|দঃ\s*বিঃ|দ\.\s*বি\.|পেনাল\s*কোড|penal code", "criminal_procedure_11"),
    (r"ফৌজা?[দধ]ারি\s*কার্যবিধি|সি\.?\s*আর\.?\s*পি\.?\s*সি|criminal procedure", "criminal_procedure_75"),
    (r"দেওয়ানি\s*কার্যবিধি|সিপিসি|civil procedure", "other_86"),
    (r"ব্যাংকার\s*বহি", "other_1392"),
    (r"সাক্ষ্য\s*আইন|এভিডেন্স\s*" + _ACT + "|evidence act", "other_24"),
    (r"সুনি(?:র্)?দি(?:র্)?স্ট\s*প্রতিকার|specific relief", "other_36"),
    (r"অ[\s-]*কৃসি\s*প্রজা\s*স্বত্ব", "land_232"),
    (r"প্রজা\s*স্বত্ব|টেনান্সি\s*" + _ACT + "|acquisition and tenancy", "land_241"),
    (r"সম্পত্তি\s*হস্তান্তর|টি\.?পি\.?\s*" + _ACT + "|transfer of property", "other_48"),
    (r"তামাদি|limitation act", "other_88"),
    (r"চুক্তি\s*আইন|contract act", "other_26"),
    (r"রেজি(?:স্ট্রে|স্টে)সন\s*" + _ACT + "|registration act", "land_90"),
    (r"(?:মুসলিম|মুসলমান)\s*পারিবারিক|muslim family", "family_305"),
    (r"পারিবারিক\s*আদালত", "family_1444"),
    (r"(?:মুসলিম|মুসলমান)?\s*(?:বিবাহ|বিয়ে)\s*(?:ও|এবং)\s*(?:তালাক|(?:বিবাহ\s*)?বিচ্ছেদ)[^।]{0,15}(?:নিবন্ধন|রেজি)", "family_476"),
    (r"মুসলিম\s*(?:বিবাহ|বিয়ে)[\s-]*বিচ্ছেদ|dissolution of muslim", "family_180"),
    (r"হিন্দু\s*বিবাহ\s*নিবন্ধন", "family_1105"),
    (r"যৌতুক\s*(?:নিরোধ|নিসিদ্ধ)", "women_children_1256"),
    (r"নারি\s*ও\s*সিসু\s*নির্যাতন", "women_children_835"),
    (r"বাল্য\s*(?:বিবাহ|বিয়ে)", "women_children_1207"),
    (r"পারিবারিক\s*সহিংসতা", "women_children_1063"),
    (r"হস্তান্তর\s*যোগ্য\s*দলিল|এন\.?\s*আই\.?\s*" + _ACT + "|negotiable", "money_recovery_46"),
    (r"অভিভাবক[^।]{0,8}প্রতিপাল্য|গার্ডিয়ান|guardians and wards", "family_64"),
    (r"বিসেস\s*বিবাহ|special marriage", "other_25"),
    (r"(?:বাটোয়ারা|বন্টন)\s*আইন|partition act", "other_68"),
    (r"(?:উত্তরাধি[^\s।]{0,8}|সাকসেসন)\s*" + _ACT + "|succession act", "family_138"),
    (r"সংবিধান", "other_367"),
    (r"সাবালকত্ব|মেজরিটি", "other_33"),
    (r"ইপিজেড\s*স্রম", "labour_1285"),
    (r"স্রম\s*আইন", "labour_952"),
    (r"কোর্ট\s*ফি", "other_21"),
    (r"ডিভোর্স\s*" + _ACT, "other_20"),
    (r"পিতা[\s-]*মাতার\s*ভরন", "other_1132"),
    (r"ভোক্তা[\s-]*অধিকার", "consumer_1014"),
    (r"তথ্য\s*ও\s*যোগাযোগ\s*প্রযুক্তি|আইসিটি", "cybercrime_950"),
    (r"সাইবার\s*সুরক্সা\s*আইন", "cybercrime_1710"),
    (r"প[রর্]*[নর্]*(?:নো|ন)গ্রাফি", "other_1091"),
    (r"অর্থ\s*ঋন\s*আদালত", "money_recovery_901"),
    (r"গ্রাম\s*আদালত", "family_938"),
    (r"মুসলিম\s*ব্যক্তিগত\s*আইন|সরিয়া?ত?\s*আইন[^।]{0,12}প্রয়োগ", "other_173"),
    (r"স্ট্যাম্প\s*" + _ACT, "other_77"),
    (r"ভুমি\s*অপরাধ", "land_1454"),
    (r"(?:অধিগ্রহন|হুকুম\s*দখল)[^।]{0,12}আইন", "land_1220"),
    (r"মাদক\s*দ্রব্য", "criminal_procedure_1276"),
    (r"সিসু\s*আইন", "women_children_1119"),
    (r"কপিরাইট", "consumer_1452"),
    (r"ট্রেডমার্ক", "consumer_1010"),
    (r"তথ্য\s*অধিকার", "consumer_1011"),
    (r"ঢাকা\s*(?:মহানগরি?|মেট্রোপলিটন)\s*পুলিস", "other_511"),
    (r"ব্যাংক[\s-]*কোম্পানি", "other_751"),
    (r"সন্ত্রাস\s*বিরোধি", "other_1009"),
    (r"জন্ম\s*ও\s*মৃত্যু\s*নিবন্ধন", "civil_registration_921"),
    (r"ডিজিটাল\s*নিরাপত্তা|সাইবার\s*নিরাপত্তা|বাড়ি\s*ভাড়া|আয়কর|বিসেস\s*ক্সমতা|সড়ক\s*পরিবহন|কোম্পানি\s*আইন|মানব\s*পাচার", None),
]

_NUM = r"(?<![০-৯0-9])[০-৯0-9]{1,3}(?![০-৯0-9])(?:\s?[ক-ঝA-Ha-h](?![\u0980-\u09ffA-Za-z]))?(?:\s*\(\s*[^()\s]{1,4}\s*\))*"
_LIST = rf"{_NUM}(?:\s*(?:,|;|ও|এবং|বা|অথবা|কিংবা|/)\s*{_NUM})*"
_WORD = r"(?:ধারা|অনুচ্ছেদ)"
# "১৯(৩) উপ-ধারা" cites section 19, but in "উপধারা ২" the number is only a sub-section.
_CITATION = re.compile(
    rf"(?P<before>{_LIST})\s*(?:[-–]?\s*(?:এর|নং|নম্বর|নাম্বার|তম))?\s*(?:(?<=\))\s*উপ[\s-]*)?{_WORD}"
    rf"|(?<!উপ)(?<!উপ-)(?<!উপ ){_WORD}(?:সমূহ|গুলো)?\s*[-–:]?\s*(?P<after>{_LIST})(?!\s*(?:সাল|টাকা|বছর|দিন|মাস|জন|শতাংশ))"
)
_REACH = 1200  # characters over which "এই আইনের" may refer back to a named Act
# Any other "<something> আইন" names an Act this table does not know, unless the word before
# it points back ("এই আইনের"). It must not let a number attach to an Act named earlier.
_OTHER_ACT = re.compile(r"(?P<lead>[^\s।,;:()‘’“”'\"]*)[\s-]*(?:আইন(?![জগািসও])|অধ্যাদেস|অর্ডিন্যান্স|বিধিমালা)")
_POINTS_BACK = {"এই", "এ", "উক্ত", "একই", "অত্র", "ওই", "ঐ", "সেই", "আলোচ্য", "উল্লেখিত", "উল্লিখিত", "বর্নিত"}
_YEAR = re.compile(r"(?<![০-৯0-9])(?:১[৭-৯]|২০|1[7-9]|20)[০-৯0-9]{2}(?![০-৯0-9])")


@dataclass(frozen=True)
class Citation:
    act_id: str | None
    number: str
    provision_id: str | None
    how: str
    start: int

    @property
    def explicit(self) -> bool:
        """The Act is printed next to the number. Only these are used as labels."""
        return self.provision_id is not None and self.how != "last Act named"


class CitationResolver:
    def __init__(self, sections: dict[str, dict[str, str]], years: dict[str, int] | None = None):
        """`sections` maps Act ID -> {normalized section number -> provision ID}; `years` maps Act ID -> year."""
        self.sections = sections
        self.years = years or {}
        self.names = [(re.compile(_nfc(p), re.IGNORECASE), act) for p, act in ACT_NAMES]

    @classmethod
    def from_corpus(cls, corpus: pathlib.Path) -> "CitationResolver":
        sections: dict[str, dict[str, str]] = {}
        years: dict[str, int] = {}
        with corpus.open(encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                number = cls.number(str(row.get("provision_no_ascii") or row.get("provision_no_bn") or ""))
                sections.setdefault(row["act_id"], {}).setdefault(number, row["provision_id"])
                # The title carries the year of enactment; act_year is the gazette year of some Acts.
                title = _YEAR.findall(f"{row.get('act_title_en') or ''} {row.get('act_title_bn') or ''}")
                if title or row.get("act_year"):
                    years.setdefault(row["act_id"], int((title[-1] if title else str(row["act_year"])).translate(_DIGITS)))
        return cls(sections, years)

    @staticmethod
    def number(raw: str) -> str:
        """Section number without sub-sections: '১৪৪(ক)' -> '144', '৬৫ খ' -> '65B'."""
        text = re.sub(r"\(.*", "", raw.translate(_DIGITS)).replace(" ", "").upper()
        return "".join(_SUFFIX.get(c, c) for c in text)

    def _in_force(self, act: str | None, after_name: str, published: int | None) -> str | None:
        """The Act itself, or None when the text must mean an earlier Act of the same name."""
        year = self.years.get(act)
        if act is None or year is None:
            return act
        printed = _YEAR.search(after_name)
        if printed and abs(int(printed.group().translate(_DIGITS)) - year) > 1:
            return None
        return None if published is not None and published < year else act

    def resolve(self, text: str, published: int | None = None) -> list[Citation]:
        """All section citations in `text`. `published` is the article's year, if known."""
        text = _nfc(text)
        folded = text.translate(_FOLD)
        spans: list[tuple[int, int, str | None]] = []
        for rx, act in self.names:  # specific names come first and win over names inside them
            spans += [(m.start(), m.end(), act) for m in rx.finditer(folded)
                      if not any(a < m.end() and m.start() < b for a, b, _ in spans)]
        named = [(a, self._in_force(act, text[b: b + 22], published)) for a, b, act in spans]
        for m in _OTHER_ACT.finditer(folded):
            # "নারী ও শিশু নির্যাতন" + "দমন আইন": the tail of a known name, not another Act.
            known = any(a <= m.end() and m.start() <= b + 12 and "।" not in folded[b: m.start()] for a, b, _ in spans)
            if not known and m.group("lead") not in _POINTS_BACK:
                named.append((m.start(), None))
        named.sort(key=lambda pair: pair[0])
        found = []
        for m in _CITATION.finditer(text):
            start = max(text.rfind("।", 0, m.start()), text.rfind("\n", 0, m.start()))
            stop = text.find("।", m.end())
            stop = len(text) if stop < 0 else stop
            same = [act for at, act in named if start < at < m.start()]
            after = [act for at, act in named if m.end() <= at < min(stop, m.end() + 25)]
            earlier = [(at, act) for at, act in named if at <= start]
            if same:
                act, how = same[-1], "same sentence"
            elif after:
                act, how = after[0], "directly after"
            elif earlier and m.start() - earlier[-1][0] < _REACH:
                act, how = earlier[-1][1], "last Act named"
            else:
                act, how = None, "no Act named"
            for raw in re.findall(_NUM, m.group("before") or m.group("after")):
                number = self.number(raw)
                known = self.sections.get(act, {}) if act else {}
                spelled = _SPELLED.match(raw.translate(_DIGITS))
                if spelled and spelled.group(1) + _SPELLED_LETTER[spelled.group(2)] in known:
                    number = spelled.group(1) + _SPELLED_LETTER[spelled.group(2)]
                provision = known.get(number)
                found.append(Citation(act, number, provision, how, m.start()))
        return found
