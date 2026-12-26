"""Do two people read the same printed citations in the same way?

    python scripts/113_citation_agreement.py --draw       # once: 30 reserved and 30 legacy rows for the second reader
    python scripts/113_citation_agreement.py --score --run-id citation_agreement_v1

--draw picks the rows with a fixed seed. It writes a private sheet with empty answers for the second
reader (Sifat) into data/interim/, and the public list of row keys that the first reader (Sorup) needs.
The answers of the first reader are never copied into the sheet of the second one.

--score joins both sheets when both are filled in. Almost every answer will be "y", and Cohen's kappa
is unstable then, so the raw agreement with an exact interval and every disagreement are reported too.
No retriever is involved, so nothing about the reserved articles is scored.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

FIRST = Path("data/interim/advocate_citation_review_v1.csv")
SECOND = Path("data/interim/advocate_citation_agreement_second_reader_v1.csv")
KEYS = Path("data/annotation/citation_agreement_rows_v1.csv")
PER_PART, SEED = 30, 20261226
ANSWER, SHOWN = "same_citation_y_n", ("part", "printed_text", "matched_act", "matched_section")
MEANING = {"y": "y", "yes": "y", "n": "n", "no": "n"}


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def write(path: Path, rows: list[dict], columns: tuple[str, ...]) -> None:
    if path.exists():
        raise FileExistsError(f"{path} exists; the rows were already drawn")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def draw(rows: list[dict], per_part: int = PER_PART, seed: int = SEED) -> list[dict]:
    """The same number of rows from each part, without the first reader's answer or note."""
    rng, out = np.random.default_rng(seed), []
    for part in ("reserved", "legacy"):
        pool = sorted((r for r in rows if r["part"] == part), key=lambda r: (r["item_id"], r["provision_id"]))
        out += [pool[i] for i in rng.choice(len(pool), per_part, replace=False)]
    return [{k: v for k, v in r.items() if k not in (ANSWER, "note")} | {ANSWER: "", "note": ""} for r in out]


def agreement(first: list[dict], second: list[dict]) -> dict:
    """Raw agreement, Cohen's kappa and the rows on which the two readers differ."""
    from scipy.stats import binomtest

    answer = {(r["item_id"], r["provision_id"]): MEANING.get(r[ANSWER].strip().lower()) for r in first}
    pairs = [((r["item_id"], r["provision_id"]), answer.get((r["item_id"], r["provision_id"])), MEANING.get(r[ANSWER].strip().lower())) for r in second]
    if missing := [key for key, a, b in pairs if a is None or b is None]:
        raise SystemExit(f"{len(missing)} of {len(pairs)} rows are not answered by both readers, for example {missing[0]}")
    n, same = len(pairs), sum(a == b for _, a, b in pairs)
    share = [Counter(p[i] for p in pairs)["y"] / n for i in (1, 2)]
    chance = share[0] * share[1] + (1 - share[0]) * (1 - share[1])
    interval = binomtest(same, n).proportion_ci(method="exact")
    return {"rows": n, "agree": same, "agreement": round(same / n, 4), "agreement_ci95_exact": [round(interval.low, 4), round(interval.high, 4)],
            "cohen_kappa": None if chance == 1 else round((same / n - chance) / (1 - chance), 4), "prevalence_adjusted_kappa": round(2 * same / n - 1, 4),
            "share_y": {"first_reader": round(share[0], 4), "second_reader": round(share[1], 4)},
            "disagreements": [{"item_id": key[0], "provision_id": key[1], "first_reader": a, "second_reader": b} for key, a, b in pairs if a != b]}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--draw", action="store_true")
    action.add_argument("--score", action="store_true")
    parser.add_argument("--run-id")
    args = parser.parse_args()
    if args.draw:
        rows = draw(read(FIRST))
        write(SECOND, rows, (*SHOWN, ANSWER, "note", "item_id", "provision_id"))
        write(KEYS, rows, ("part", "item_id", "provision_id"))
        print(f"wrote {SECOND} (private, for the second reader) and {KEYS} (row keys for the first reader)")
        return
    if not args.run_id:
        parser.error("--run-id is required with --score")
    out_path = Path("results/runs") / f"{args.run_id}.json"
    if out_path.exists():
        raise FileExistsError(f"Frozen output exists: {out_path}. Choose a new --run-id.")
    second = read(SECOND)
    results = {"all": agreement(read(FIRST), second)} | {part: agreement(read(FIRST), [r for r in second if r["part"] == part]) for part in ("reserved", "legacy")}
    out_path.write_text(json.dumps({"run_id": args.run_id, "script": "scripts/113_citation_agreement.py", "seed": SEED, "results": results}, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
