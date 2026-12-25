"""Relevance labels from sections that advocates printed in their own published replies and articles.

    python scripts/99_build_advocate_citation_set.py             # labels and review sheet, seconds
    python scripts/99_build_advocate_citation_set.py --encode    # also the private query vectors, ~7 min on CPU

Nobody on the team judges relevance here. src/dhara/citations.py reads the Act name and
section number out of the text, and a person only confirms that the printed citation
and the section ID are the same. Only explicit citations count (Act named next to the
number); "section 7 of this Act" is ignored because it is easier to misread.

Two kinds of item:

    reply    the advocate's answer to one reader question that is already in the 480
    article  a LawyersClub Bangladesh article. The query is its headline, or headline plus
             opening; the labels are the sections cited anywhere in the article

Articles that already supplied one of our questions are marked `legacy`. All others are
new to the project and are split once, by a hash of the URL, into `development` and
`reserved`. Reserved articles must not be scored before the method is locked
(configs/blp_demand_study_v1.json).

Public output holds URLs and section IDs only. Headlines, openings and snippets are
newspaper text and stay in data/interim/, which git ignores.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dhara.citations import CitationResolver  # noqa: E402
from dhara.normalize import light  # noqa: E402

CORPUS = Path("data/processed/corpus_v1.jsonl")
PROBES = Path("data/processed/probe_questions_v2.jsonl")
ARTICLES = Path("data/interim/mined_articles.jsonl")
POOL = Path("data/interim/questions_pool.jsonl")
REPLIES = Path("data/interim/lawyer_answers.jsonl")
PUBLIC = Path("data/processed/advocate_citations_v1.jsonl")
PRIVATE_TEXT = Path("data/interim/advocate_articles_v1.jsonl")
REVIEW = Path("data/interim/advocate_citation_review_v1.csv")
INDEX = Path("models/index_bge_m3_acttitle_v1")
OPENING_WORDS = 70


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def published_year(article: dict) -> int | None:
    stamp = str(article["published"]).strip()
    if re.fullmatch(r"\d{9,13}", stamp):
        return datetime.datetime.fromtimestamp(int(stamp[:10]), datetime.timezone.utc).year
    match = re.match(r"(20\d\d)-", stamp)
    return int(match.group(1)) if match else None


def item_id(url: str) -> str:
    return "article_" + hashlib.sha256(url.encode("utf-8")).hexdigest()[:10]


def part_of(url: str) -> str:
    return "reserved" if int(hashlib.sha256(url.encode("utf-8")).hexdigest(), 16) % 2 else "development"


def cited(resolver: CitationResolver, text: str, year: int | None) -> tuple[Counter, dict[str, str]]:
    """How often each section is explicitly cited, and one printed snippet per section."""
    clean, counts, snippet = light(text), Counter(), {}
    for c in resolver.resolve(clean, year):
        if c.explicit:
            counts[c.provision_id] += 1
            snippet.setdefault(c.provision_id, re.sub(r"\s+", " ", clean[max(0, c.start - 90): c.start + 40]))
    return counts, snippet


def build() -> tuple[list[dict], list[dict], list[dict]]:
    resolver = CitationResolver.from_corpus(CORPUS)
    probes = {p["qid"] for p in read_jsonl(PROBES)}
    articles = {a["source_url"]: a for a in read_jsonl(ARTICLES)}
    pool = {q["qid"]: q for q in read_jsonl(POOL)}
    behind = defaultdict(list)
    for q in pool.values():
        behind[q["source_url"]].append(q["qid"])
    public, private, review = [], [], []

    def add(item: dict, counts: Counter, snippet: dict) -> None:
        ordered = [p for p, _ in counts.most_common()]
        public.append({**item, "cited_provision_ids": ordered, "mentions": [counts[p] for p in ordered],
                       "status": "string_match_unreviewed"})
        review.extend({"item_id": item["item_id"], "part": item["part"], "provision_id": p, "printed_text": snippet[p],
                       "same_citation_y_n": "", "note": ""} for p in ordered)

    for reply in read_jsonl(REPLIES):
        qid = reply["qid"]
        if qid not in probes:
            continue
        year = published_year(articles[pool[qid]["source_url"]])
        counts, snippet = cited(resolver, reply["answer_verbatim"], year)
        if counts:
            add({"item_id": f"reply_{qid}", "kind": "reply", "part": "legacy", "qids": [qid],
                 "source_url": pool[qid]["source_url"], "published_year": year}, counts, snippet)
    for url, article in articles.items():
        if not article["source"].startswith("lawyersclub"):
            continue
        year = published_year(article)
        counts, snippet = cited(resolver, f"{article['title']}।\n{article['text']}", year)
        if not counts:
            continue
        qids = sorted(set(behind[url]) & probes)
        add({"item_id": item_id(url), "kind": "article", "part": "legacy" if behind[url] else part_of(url), "qids": qids,
             "source_url": url, "published_year": year}, counts, snippet)
        title = light(article["title"])
        private.append({"item_id": item_id(url), "title": title,
                        "title_opening": f"{title}। {' '.join(light(article['text']).split()[:OPENING_WORDS])}"})
    return public, private, review


def write_review_sheet(review: list[dict]) -> None:
    """One row per citation, with the matched Act and section in words. Reserved articles come first."""
    wanted, words = {r["provision_id"] for r in review}, {}
    for c in read_jsonl(CORPUS):
        if c["provision_id"] in wanted and c["provision_id"] not in words:
            titles = dict.fromkeys(t for t in (c["act_title_bn"], c["act_title_en"]) if t)
            words[c["provision_id"]] = {"matched_act": " / ".join(titles),
                                        "matched_section": f"{c['provision_kind']} {c['provision_no_ascii']}: {c['provision_title_bn'] or '(no heading)'}"}
    order = {"reserved": 0, "legacy": 1, "development": 2}
    with REVIEW.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["part", "printed_text", "matched_act", "matched_section", "same_citation_y_n", "note", "item_id", "provision_id"])
        writer.writeheader()
        writer.writerows({**r, **words[r["provision_id"]]} for r in sorted(review, key=lambda r: (order[r["part"]], r["item_id"])))


def write_new(path: Path, text: str, force: bool) -> None:
    if path.exists() and not force and path.read_text(encoding="utf-8") != text:
        raise FileExistsError(f"{path} exists with different content. Freeze a new version instead.")
    path.write_text(text, encoding="utf-8", newline="\n")


def encode(private: list[dict]) -> None:
    from sentence_transformers import SentenceTransformer

    manifest = json.loads((INDEX / "manifest.json").read_text(encoding="utf-8"))
    pool = {q["qid"]: q["question_bn"] for q in read_jsonl(POOL)}
    qids = [p["qid"] for p in read_jsonl(PROBES)]
    sets = {"verbatim": (qids, [light(pool[q]) for q in qids]),
            "advocate_title": ([r["item_id"] for r in private], [r["title"] for r in private]),
            "advocate_title_opening": ([r["item_id"] for r in private], [r["title_opening"] for r in private])}
    model = SentenceTransformer(manifest["checkpoint"], revision=manifest.get("revision"), device="cpu")
    model.max_seq_length = manifest["max_seq_length"]
    for name, (ids, texts) in sets.items():
        vectors = model.encode(texts, batch_size=16, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        np.save(INDEX / f"{name}_query.npy", vectors.astype(np.float32))
        (INDEX / f"{name}_query.json").write_text(json.dumps(ids), encoding="utf-8")
        print(f"encoded {len(ids)} {name}", flush=True)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--encode", action="store_true", help="also encode the private query texts with the index's encoder")
    parser.add_argument("--force", action="store_true", help="overwrite outputs that differ (only before the set is frozen)")
    args = parser.parse_args()
    public, private, review = build()
    write_new(PUBLIC, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in public), args.force)
    write_new(PRIVATE_TEXT, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in private), args.force)
    if REVIEW.exists():
        print(f"{REVIEW} exists and may hold a person's answers, so it was left alone")
    else:
        write_review_sheet(review)
    print("items:", dict(Counter((r["kind"], r["part"]) for r in public)))
    print("legacy questions with an advocate citation:", len({q for r in public for q in r["qids"]}))
    print("citations to confirm by part:", dict(Counter(r["part"] for r in review)))
    if args.encode:
        encode(private)


if __name__ == "__main__":
    main()
