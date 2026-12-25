"""Two jobs for an open LLM on the university GPU. Any OpenAI-compatible server works.

    vllm serve Qwen/Qwen3.5-9B --port 8000
    python scripts/105_llm_jobs.py write_questions --model Qwen/Qwen3.5-9B
    python scripts/105_llm_jobs.py closed_book     --model Qwen/Qwen3.5-9B
    python scripts/105_llm_jobs.py score_closed_book --model Qwen/Qwen3.5-9B --run-id closed_book_qwen35_9b_v1

write_questions   Citizen-style Bangla questions for a section, written from the section
                  text alone. Two groups: `asked`, the sections citizens asked about
                  (--per-section questions each), and `random`, sections drawn at random
                  from the corpus. Rows have the format of train_full_v1.jsonl, so
                  scripts/101 --dhara-synthetic can use them. Question: does a better
                  writer close the wording gap once the sections are right?
closed_book       The model names Act and section from memory, without retrieval. It is
                  the answer to "why not simply ask an LLM?".
score_closed_book Matches the named Acts to the corpus and scores the first five answers.

Only released paraphrases and statute texts are sent to the server. Answers are appended
to data/interim/llm/, so a stopped job continues where it was.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import unicodedata
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dhara.provision_eval import cluster_interval  # noqa: E402

CORPUS = Path("data/processed/corpus_v1.jsonl")
PROBES = Path("data/processed/probe_questions_v2.jsonl")
OUT = Path("data/interim/llm")
BENGALI_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")

WRITE = """You write questions the way ordinary people in Bangladesh send them to the legal advice column of a newspaper.
You get one section of a statute. Write {n} different questions in everyday Bangla from people whose problem this section answers.
Each person tells what happened to them in two to five sentences and then asks what they can do.
They do not know the law. Never name an Act or a section number, and do not copy legal terms from the section.
Use different people, places and details each time. Write one question per line and nothing else."""
CLOSED = """You know the statutes of Bangladesh. Name the provisions that answer the question, most relevant first, at most five.
Write one provision per line in exactly this form and nothing else:
Act name in English | Act name in Bangla | year of the Act | section number"""


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def slug(model: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", model.lower()).strip("_")


def ask(args, system: str, user: str) -> str | None:
    body = {"model": args.model, "temperature": args.temperature, "max_tokens": args.max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    for attempt in range(3):
        try:
            request = urllib.request.Request(args.url.rstrip("/") + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
            with urllib.request.urlopen(request, timeout=300) as reply:
                return json.loads(reply.read())["choices"][0]["message"]["content"].strip()
        except (OSError, KeyError, ValueError) as error:
            print(f"   attempt {attempt + 1} failed: {error!r}"[:160], flush=True)
            time.sleep(2 * attempt)
    return None


def run(args, path: Path, jobs: list[tuple[str, str, str]]) -> None:
    """jobs are (key, system, user). Answers are appended; a key that is already in the file is skipped."""
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {r["key"] for r in read_jsonl(path)} if path.exists() else set()
    jobs = [j for j in jobs if j[0] not in done][: args.limit]
    failed = 0
    with path.open("a", encoding="utf-8", newline="\n") as fh, ThreadPoolExecutor(args.parallel) as pool:
        for i, (job, text) in enumerate(zip(jobs, pool.map(lambda j: ask(args, j[1], j[2]), jobs)), 1):
            if text is None:
                failed += 1
            else:
                fh.write(json.dumps({"key": job[0], "raw": text}, ensure_ascii=False) + "\n")
                fh.flush()
            if i % 50 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} done, {failed} failed", flush=True)
    if failed:
        raise SystemExit(f"{failed} requests failed; run the same command again to fill the gaps")


def question_lines(raw: str) -> list[str]:
    """One question per line, without numbering, quotes or lines that are not Bangla."""
    lines = (re.sub(r"^\s*(?:[\d০-৯]+[.)।:]|[-*•])\s*", "", line).strip(" \"“”") for line in raw.splitlines())
    return [line for line in lines if len(line) >= 30 and len(re.findall(r"[\u0980-\u09ff]", line)) > 0.5 * len(re.sub(r"\s", "", line))]


def write_questions(args) -> None:
    sections: dict[str, list[dict]] = defaultdict(list)
    for row in read_jsonl(CORPUS):
        sections[row["provision_id"]].append(row)
    asked = sorted({g for p in read_jsonl(PROBES) for g in p["gold_provision_ids"]})
    rest = sorted(set(sections) - set(asked))
    random = [rest[i] for i in np.random.default_rng(0).permutation(len(rest))[: args.random_sections]]
    jobs = []
    for group, names, count in (("asked", asked, args.per_section), ("random", random, 1)):
        for name in names:
            first = sections[name][0]
            body = " ".join(r["text_bn"] for r in sorted(sections[name], key=lambda r: r["sub_idx"]))[:4000]
            text = f"{first['act_title_bn'] or first['act_title_en']}\n{first['provision_title_bn'] or ''}\n{body}"
            jobs.append((f"{group}|{name}|{count}", WRITE.format(n=count), text))
    raw = OUT / f"questions__{slug(args.model)}.jsonl"
    run(args, raw, jobs)
    rows = []
    for answer in read_jsonl(raw):
        group, name, count = answer["key"].split("|")
        for i, text in enumerate(question_lines(answer["raw"])[: int(count)]):
            rows.append({"qid": f"llm_{group}_{name}_{i}", "question_bn": text, "gold_provision_ids": [name], "group": group, "model": args.model})
    path = OUT / f"train_llm__{slug(args.model)}.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
    print(f"{len(rows)} questions in {path}: {dict(Counter(r['group'] for r in rows))}. Read 50 of them before using the file.")


def closed_book(args) -> None:
    run(args, OUT / f"closed_book__{slug(args.model)}.jsonl", [(p["qid"], CLOSED, p["question_bn"]) for p in read_jsonl(PROBES)])


def trigrams(name: str) -> set[str]:
    name = unicodedata.normalize("NFC", name or "").lower().translate(BENGALI_DIGITS)
    name = " " + " ".join(re.findall(r"[a-z\u0980-\u09ff]+", re.sub(r"\b(the|of|and|act|ordinance|bangladesh)\b", " ", name))) + " "
    return {name[i: i + 3] for i in range(len(name) - 2)}


class ActMatcher:
    """Finds the corpus Act that a model means. Lenient on spelling: the year may be off by one, or be wrong if the name is nearly exact."""

    def __init__(self, corpus: list[dict]):
        self.acts, self.sections = {}, {}
        for r in corpus:
            self.acts.setdefault(r["act_id"], (r["act_year"], [trigrams(r["act_title_en"]), trigrams(r["act_title_bn"])]))
            self.sections.setdefault((r["act_id"], (r["provision_no_ascii"] or "").upper()), r["provision_id"])

    def act(self, names: list[str], year: int | None) -> str | None:
        best, score = None, 0.0
        wanted = [t for t in map(trigrams, names) if t]
        for act_id, (act_year, titles) in self.acts.items():
            overlap = max((len(a & b) / len(a | b) for a in wanted for b in titles if b), default=0.0)
            near = year and act_year and abs(int(act_year) - year) <= 1
            if overlap >= (0.35 if near else 0.7) and overlap + 0.2 * bool(near) > score:
                best, score = act_id, overlap + 0.2 * bool(near)
        return best

    def parse(self, raw: str) -> list[tuple[str | None, str | None]]:
        """(Act ID, provision ID) of each answer line, None where nothing in the corpus matches."""
        out = []
        for line in raw.splitlines():
            parts = [x.strip() for x in line.translate(BENGALI_DIGITS).split("|")]
            if len(parts) != 4:
                continue
            year, number = re.search(r"\d{4}", parts[2]), re.search(r"\d+\s*[-(]?\s*[A-Za-zক-ঝ]?\b", parts[3])
            act = self.act(parts[:2], int(year.group()) if year else None)
            keys = [re.sub(r"[^0-9A-Zক-ঝ]", "", number.group().upper()), re.match(r"\d+", number.group()).group()] if number else []
            out.append((act, next((self.sections[act, k] for k in keys if (act, k) in self.sections), None)))
        return out


def score_closed_book(args) -> None:
    out_path = Path("results/runs") / f"{args.run_id}.json"
    if out_path.exists():
        raise FileExistsError(f"Frozen output exists: {out_path}. Choose a new --run-id.")
    corpus = read_jsonl(CORPUS)
    matcher = ActMatcher(corpus)
    act_of = {r["provision_id"]: r["act_id"] for r in corpus}
    answers = {r["key"]: r["raw"] for r in read_jsonl(OUT / f"closed_book__{slug(args.model)}.jsonl")}
    probes, rows = read_jsonl(PROBES), []
    if missing := [p["qid"] for p in probes if p["qid"] not in answers]:
        raise SystemExit(f"{len(missing)} questions have no answer yet; run closed_book again")
    for p in probes:
        named, gold = matcher.parse(answers[p["qid"]])[:5], set(p["gold_provision_ids"])
        rows.append({"qid": p["qid"], "lines": len(named), "acts_found": sum(a is not None for a, _ in named), "sections_found": sum(s is not None for _, s in named),
                     "act_hit": float(bool({a for a, _ in named} & {act_of[g] for g in gold})), "hit1": float(bool(named) and named[0][1] in gold),
                     "hit5": float(bool({s for _, s in named} & gold))})
    case = [r["qid"].rsplit("_", 1)[0] for r in rows]
    results = {m: cluster_interval(np.array([r[m] for r in rows], dtype=float), case) for m in ("act_hit", "hit1", "hit5")}
    lines = max(1, sum(r["lines"] for r in rows))
    results["share_of_named_sections_in_corpus"] = round(sum(r["sections_found"] for r in rows) / lines, 4)
    print(args.model, results)
    out_path.write_text(json.dumps({"run_id": args.run_id, "script": "scripts/105_llm_jobs.py", "status": "exploratory", "model": args.model, "prompt": CLOSED,
                                    "note": "At most five answers per question, so compare with Hit@5 of a retriever, not Hit@10.",
                                    "results": results, "per_query": rows}, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    print(f"wrote {out_path}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("job", choices=("write_questions", "closed_book", "score_closed_book"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--parallel", type=int, default=16)
    parser.add_argument("--limit", type=int, help="only this many requests, for a first look")
    parser.add_argument("--max-tokens", type=int, default=1500)
    parser.add_argument("--temperature", type=float, help="default 0.9 for writing, 0 for closed_book")
    parser.add_argument("--per-section", type=int, default=5)
    parser.add_argument("--random-sections", type=int, default=1000)
    parser.add_argument("--run-id")
    args = parser.parse_args()
    if args.temperature is None:
        args.temperature = 0.9 if args.job == "write_questions" else 0.0
    if args.job == "score_closed_book" and not args.run_id:
        parser.error("score_closed_book needs --run-id")
    {"write_questions": write_questions, "closed_book": closed_book, "score_closed_book": score_closed_book}[args.job](args)


if __name__ == "__main__":
    main()
