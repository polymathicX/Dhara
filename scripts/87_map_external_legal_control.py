"""Conservatively map a published Bangladesh legal QA control to Dhara provision IDs."""
from __future__ import annotations

import collections
import hashlib
import json
import re
from pathlib import Path

SOURCE = Path("data/external/mahadi_nllp2026/handbuilt-control-150-short.json")
DATA = Path("data/processed")


def canonical(text: str) -> str:
    return re.sub(r"^the\s+", "", " ".join(text.casefold().split())).strip()


def normalized_question(text: str) -> str:
    return " ".join(text.casefold().split())


def main() -> None:
    control = json.loads(SOURCE.read_text(encoding="utf-8"))
    provenance = json.loads((SOURCE.parent / "source.json").read_text(encoding="utf-8"))
    assert len(control) == len({r["item_id"] for r in control}) == 150
    corpus = collections.defaultdict(set)
    chunk_to_provision = {}
    with (DATA / "corpus_v1.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            r = json.loads(line)
            chunk_to_provision[r["chunk_id"]] = r["provision_id"]
            if r["provision_kind"] == "section" and r.get("act_title_en") and r.get("provision_no_ascii"):
                corpus[(canonical(r["act_title_en"]), str(r["provision_no_ascii"]).casefold())].add(r["provision_id"])
    legacy_questions = {normalized_question(r["question_bn"]) for r in map(json.loads, (DATA / "probe_questions_v2.jsonl").open(encoding="utf-8"))}
    v6_positives, training_questions = set(), set()
    with (DATA / "train_retrieval_v6.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            v6_positives.update(chunk_to_provision[c] for c in row["positive_chunk_ids"] if c in chunk_to_provision)
            if isinstance(row.get("question"), str):
                training_questions.add(normalized_question(row["question"]))
    mappings = []
    for r in control:
        reference = r["gold_reference"]
        question = normalized_question(r["question_stem"])
        matching_contexts = [c for c in r["gold_context"] if canonical(c["section"]) == canonical(reference)]
        status, matched = "non_simple_section_reference", []
        section = None
        if "schedule" in reference.casefold():
            status = "schedule_excluded"
        else:
            m = re.fullmatch(r"(.+?),\s*Section\s+(\d+[A-Za-z]?)", reference, re.IGNORECASE)
            if m:
                section = m.group(2).casefold()
                matched = sorted(corpus.get((canonical(m.group(1)), section), set()))
                status = "mapped" if len(matched) == 1 else ("missing_section" if not matched else "ambiguous_section")
        if status == "mapped" and len(matching_contexts) != 1:
            status = "source_context_mismatch"
        # A target citation in the stem is a lookup clue, not evidence of
        # leakage from our mapping. Report it so easy lookups can be stratified.
        digit_map = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
        stem = question.translate(digit_map)
        citation_in_stem = False
        if section:
            number = re.escape(section)
            citation_in_stem = bool(re.search(rf"(?:\bsection\s+{number}\b|ধারা\s*{number}\b|\b{number}\s*(?:নং\s*)?ধারা)", stem, re.IGNORECASE))
        mappings.append({"item_id": r["item_id"], "language": r["language"], "act": r["act"],
                         "published_reference": reference, "mapping_status": status,
                         "provision_ids": matched if status == "mapped" else [],
                         "matching_source_contexts": len(matching_contexts),
                         "target_section_mentioned_in_stem": citation_in_stem,
                         "exact_legacy_question_overlap": question in legacy_questions,
                         "exact_v6_training_question_overlap": question in training_questions,
                         "source_provision_seen_by_v6_training": bool(set(matched) & v6_positives),
                         "legal_version_verified": False,
                         "label_scope": "published governing-section citation, not exhaustive legal relevance"})
    mapped = [r for r in mappings if r["mapping_status"] == "mapped"]
    output = Path("data/processed/mahadi_control_provision_map_v1.jsonl")
    with output.open("x", encoding="utf-8", newline="\r\n") as stream:
        for row in mappings:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {"built_by": "scripts/87_map_external_legal_control.py", "source": provenance,
               "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(), "n_source_items": len(control),
               "mapping_status_counts": dict(collections.Counter(r["mapping_status"] for r in mappings)),
               "mapped_languages": dict(collections.Counter(r["language"] for r in mapped)),
               "mapped_unique_provisions": len({p for r in mapped for p in r["provision_ids"]}),
               "mapped_explicit_target_citation_in_stem": sum(r["target_section_mentioned_in_stem"] for r in mapped),
               "mapped_exact_legacy_question_overlap": sum(r["exact_legacy_question_overlap"] for r in mapped),
               "mapped_exact_v6_training_question_overlap": sum(r["exact_v6_training_question_overlap"] for r in mapped),
               "mapped_provision_seen_by_v6_training": sum(r["source_provision_seen_by_v6_training"] for r in mapped),
               "limitations": "Exact identifiers only. Source MCQs were generated and answer keys were reviewed by legally trained reviewers; this mapping does not perform legal review. No provision-version or semantic/near-duplicate validation yet. Excludes schedules. No model predictions collected."}
    report = Path("results/runs/mahadi_control_mapping_v1.json")
    with report.open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
