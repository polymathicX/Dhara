"""Automated audits of the gold set and release file, for the paper's dataset section.

    python scripts/79_gold_audits.py

Roadmap items 1.4 (proxy), 1.8, 4.2, 4.3 (docs/research/archive/ROADMAP.md). Every
check here is mechanical; each writes counts and qids, never question or reply
text, so the output is safe to commit.

1. **Advocate agreement (proxy for expert validation).** 330 gold questions come
   from newspaper columns whose published reply was written by a practising
   advocate (data/interim/lawyer_answers.jsonl, git-ignored, copyrighted). When
   the reply names an Act, we test whether it names one of the Acts in our gold
   label: by the Act's year appearing in the reply AND at least one distinctive
   title word appearing, or by a long title-word overlap. This is a heuristic and
   the annotators could read the reply, so it measures consistency with the
   advocate, not independent agreement. It is still the only expert signal in
   the data, and the disagreement qids are the list a lawyer should look at first.
2. **Near-duplicates** among gold questions (newspaper columns reprint) and
   between synthetic training questions and held-out gold, by character 3–5-gram
   TF-IDF cosine.
3. **PII scan** of the release file: phone numbers, NID-length digit runs,
   emails, URLs, in Bangla or ASCII digits.
4. **Release-file consistency** with the adjudicated gold (domain labels).
5. **Label shape**: provisions and Acts per question, resolution provenance.
"""

from __future__ import annotations

import collections
import json
import pathlib
import re
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from dhara.normalize import light  # noqa: E402

P = pathlib.Path("data/processed")
BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
STOP = {"আইন", "অধ্যাদেশ", "বিধিমালা", "act", "ordinance", "the", "of", "and", "বাংলাদেশ", "bangladesh",
        "সংশোধন", "(", ")", "ও", "এবং", "প্রতিরোধ", "দমন", "নিয়ন্ত্রণ", "সংক্রান্ত"}


def read_jsonl(path: pathlib.Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def words(text: str) -> set[str]:
    text = light(text or "").lower().translate(BN_DIGITS)
    return {w for w in re.findall(r"[ঀ-৿a-z]+", text) if len(w) > 2 and w not in STOP}


def advocate_agreement(gold: list[dict], acts: dict) -> dict:
    path = pathlib.Path("data/interim/lawyer_answers.jsonl")
    if not path.exists():
        return {"skipped": "lawyer_answers.jsonl not present"}
    replies = {r["qid"]: r for r in read_jsonl(path)}
    year_rx = re.compile(r"(1[89]\d\d|20[0-2]\d)")

    def reply_years(r: dict) -> set[str]:
        return set(year_rx.findall(light(r["answer_verbatim"]).translate(BN_DIGITS)))

    # A year printed in (nearly) every reply is a page footer, not a statute citation.
    freq = collections.Counter(y for r in replies.values() for y in reply_years(r))
    footer = {y for y, c in freq.items() if c > 0.5 * len(replies)}
    # "2021" in 23 replies is scrape noise: the recovered page text runs on into an
    # unrelated article ("2021 সালের আগস্টে ... তালেবান"), checked by hand 2026-09-25.
    footer |= {"2021"}
    out = collections.Counter()
    disagree, agree = [], []
    for g in gold:
        rep = replies.get(g["qid"])
        if not g["answerable"] or rep is None:
            continue
        out["answerable_with_reply"] += 1
        if not rep["names_act"]:
            out["reply_names_no_act"] += 1
            continue
        out["reply_names_act"] += 1
        years = reply_years(rep) - footer
        if not years:
            out["reply_names_act_but_no_statute_year"] += 1
            continue
        out["reply_cites_statute_year"] += 1
        text = light(rep["answer_verbatim"]).lower().translate(BN_DIGITS)
        reply_words = words(text)
        gold_acts = {p.rsplit("_s", 1)[0] for p in g["relevant_provision_ids"]}
        year_hit = any(acts.get(a, {}).get("year") in years for a in gold_acts)
        title_hit = any(len((words(acts[a]["bn"]) | words(acts[a]["en"])) & reply_words) >= 2
                        for a in gold_acts if a in acts)
        out["year_match"] += year_hit
        out["title_word_match"] += title_hit
        hit = year_hit or title_hit
        out["gold_act_consistent_with_reply" if hit else "gold_act_not_in_reply"] += 1
        (agree if hit else disagree).append(g["qid"])
    n = out["reply_cites_statute_year"]
    return {
        **out,
        "footer_years_excluded": sorted(footer),
        "consistency_rate_among_replies_citing_a_year": round(out["gold_act_consistent_with_reply"] / n, 4) if n else None,
        "method": "reply cites a statute year (footer years excluded); gold Act counted consistent if one of its "
                  "years appears or >=2 distinctive title words appear. Replies transliterate English Act names "
                  "into Bangla script, so title matching under-counts; successor laws (e.g. Family Courts "
                  "Ordinance 1985 -> Family Courts Act 2023) count as disagreement. Heuristic lower bound; "
                  "annotators could read the reply, so consistency, not independent agreement.",
        "disagreement_qids": disagree,
    }


def near_duplicates(texts_a: list[str], texts_b: list[str] | None, threshold: float) -> list[tuple[int, int, float]]:
    from sklearn.feature_extraction.text import TfidfVectorizer

    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)
    vec.fit(texts_a + (texts_b or []))
    A = vec.transform(texts_a)
    Bm = A if texts_b is None else vec.transform(texts_b)
    sims = (A @ Bm.T).toarray()
    pairs = []
    for i in range(sims.shape[0]):
        for j in range(sims.shape[1]):
            if texts_b is None and j <= i:
                continue
            if sims[i, j] >= threshold:
                pairs.append((i, j, round(float(sims[i, j]), 3)))
    return pairs, sims


PII = {
    "bd_mobile": re.compile(r"(?:\+?88)?0?1[3-9]\d{8}"),
    "nid_like_10_13_17_digits": re.compile(r"(?<!\d)(?:\d{17}|\d{13}|\d{10})(?!\d)"),
    "email": re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"),
    "url": re.compile(r"https?://|www\."),
}


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path("results/runs/gold_audits_v1.json"))
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"Frozen output exists: {args.out}. Choose a new --out path.")
    gold = read_jsonl(P / "gold_verified_v3.jsonl")
    acts = {}
    with (P / "corpus_v1.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            a = r["provision_id"].rsplit("_s", 1)[0]
            if a not in acts:
                acts[a] = {"bn": r.get("act_title_bn") or "", "en": r.get("act_title_en") or "",
                           "year": str(r.get("act_year") or "").translate(BN_DIGITS)}
    report = {"built_by": "scripts/79_gold_audits.py"}

    # 5. label shape
    ans = [g for g in gold if g["answerable"]]
    report["label_shape"] = {
        "n_gold": len(gold), "n_answerable": len(ans),
        "provisions_per_answerable": dict(collections.Counter(len(g["relevant_provision_ids"]) for g in ans)),
        "acts_per_answerable": dict(collections.Counter(
            len({p.rsplit("_s", 1)[0] for p in g["relevant_provision_ids"]}) for g in ans)),
        "resolution": dict(collections.Counter(g["resolution"] for g in gold)),
        "n_annotators_per_row": dict(collections.Counter(len(g["annotators"] or []) for g in gold)),
        "llm_adjudicated_qids": [g["qid"] for g in gold if g["resolution"] == "llm_adjudication"],
        "annotation_mode": dict(collections.Counter(g["annotation_mode"] for g in gold)),
        "answer_source": dict(collections.Counter(g["answer_source"] for g in gold)),
        "register": dict(collections.Counter(g["register"] for g in gold)),
    }

    # 1. advocate agreement
    report["advocate_agreement"] = advocate_agreement(gold, acts)

    # 2. near duplicates
    texts = [light(g["question_bn"]) for g in gold]
    pairs, _ = near_duplicates(texts, None, 0.8)
    report["near_duplicates_within_gold"] = {
        "threshold_char_tfidf_cosine": 0.8, "n_pairs": len(pairs),
        "pairs": [(gold[i]["qid"], gold[j]["qid"], s) for i, j, s in pairs],
    }
    heldout = [r for r in read_jsonl(P / "dev_retrieval_v4.jsonl")] + [r for r in read_jsonl(P / "test_retrieval_v4.jsonl")]
    train = [r for r in read_jsonl(P / "train_retrieval_v6.jsonl")]
    htexts = [light(r["question"]) for r in heldout]
    ttexts = [light(r["question"]) for r in train]
    tpairs, sims = near_duplicates(htexts, ttexts, 0.6)
    maxsim = sims.max(axis=1)
    report["heldout_vs_v6_train_similarity"] = {
        "n_heldout": len(heldout), "n_train": len(train),
        "max_cosine_per_heldout_quantiles": {q: round(float(np.quantile(maxsim, q)), 3)
                                            for q in (0.5, 0.9, 0.99, 1.0)},
        "pairs_ge_0.6": [(heldout[i]["qid"], train[j]["qid"], train[j]["label_source"], s) for i, j, s in tpairs],
    }

    # 3. PII scan of release file
    release = read_jsonl(P / "questions_release_v2.jsonl")
    hits = collections.defaultdict(list)
    for r in release:
        t = light(r["question_bn"]).translate(BN_DIGITS).replace(" ", "")
        t_spaced = light(r["question_bn"]).translate(BN_DIGITS)
        for name, rx in PII.items():
            if rx.search(t if name != "url" and name != "email" else t_spaced):
                hits[name].append(r["qid"])
    report["pii_scan_release_v2"] = {
        "n_rows": len(release), "hits": {k: v for k, v in hits.items()},
        "pii_removed_field": dict(collections.Counter(r["pii_removed"] for r in release)),
        "note": "regex only; person names and addresses need a human pass",
    }

    # 4. release consistency
    gdom = {g["qid"]: g["domain"] for g in gold}
    mism = [r["qid"] for r in release if gdom.get(r["qid"]) != r["domain"]]
    report["release_consistency"] = {
        "rows_in_release_not_in_gold": [r["qid"] for r in release if r["qid"] not in gdom],
        "domain_mismatch_count": len(mism),
        "release_domains": dict(collections.Counter(r["domain"] for r in release)),
        "gold_v3_domains": dict(collections.Counter(gdom.values())),
    }

    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=1)
    print(f"wrote {args.out}")
    s = report
    print("label shape:", json.dumps({k: v for k, v in s["label_shape"].items() if k != "llm_adjudicated_qids"}, ensure_ascii=False))
    aa = s["advocate_agreement"]
    print("advocate:", {k: v for k, v in aa.items() if k != "disagreement_qids"})
    print("near-dup gold pairs >=0.8:", s["near_duplicates_within_gold"]["n_pairs"])
    print("heldout vs train max-sim quantiles:", s["heldout_vs_v6_train_similarity"]["max_cosine_per_heldout_quantiles"],
          "pairs>=0.6:", len(s["heldout_vs_v6_train_similarity"]["pairs_ge_0.6"]))
    print("PII:", {k: len(v) for k, v in s["pii_scan_release_v2"]["hits"].items()})
    print("release domain mismatches:", s["release_consistency"]["domain_mismatch_count"])


if __name__ == "__main__":
    main()
