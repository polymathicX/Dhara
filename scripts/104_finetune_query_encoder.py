"""Does real fine-tuning tell the same story as the closed-form adapter? Needs a GPU.

    python scripts/104_finetune_query_encoder.py --run-id finetuned_query_encoder_v1
    python scripts/104_finetune_query_encoder.py --smoke        # two steps on a CPU, writes nothing
    python scripts/104_finetune_query_encoder.py --design-only --run-id finetune_section_design_v1

The top layers of the BGE-M3 question encoder are trained; the document index stays
frozen, so nothing is re-encoded and every number can be compared with scripts 100 and
101 question by question. The loss is a softmax over all 35,938 provisions, which makes
hard-negative mining unnecessary.

Training pools, each trained once per fold:

    real                 every answered question outside the test fold, with all its sections
    flat/citizen         each asked section once          the four cells of script 101,
    flat/synthetic                                         same pairs, same size
    natural/citizen      sections as often as asked
    natural/synthetic

Every encoder is scored alone and with the votes of the closed-form adapter ("+votes"),
which come from the frozen vectors. `closed_form` is the adapter's own move of the question.
The number of steps, learning rate and temperature are the same for every pool and were
fixed before any run. All checkpoints are reported; the headline is --headline steps.
Finished folds are cached under models/, so an interrupted job continues. Repeat with
`--seed 1` and `--seed 2` under new run IDs to see how much the training varies.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dhara.adapter import AnsweredQuestionAdapter  # noqa: E402
from dhara.normalize import light  # noqa: E402
from dhara.provision_eval import METRICS, cluster_interval, group_folds  # noqa: E402

MODEL, REVISION = "BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181"
POOLS = ("real", "flat/citizen", "flat/synthetic", "natural/citizen", "natural/synthetic")
SECTION_POOLS = ("section_disjoint", "section_overlap")
NEAR_DUPLICATE_JACCARD = 0.3
DEMAND = {"flat": "each asked section once", "natural": "natural, same size"}
REPORTED = ("hit10", "ndcg10")


def import_script(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def section_training_rows(probes: list[dict], folds: np.ndarray, fold: int, seed: int) -> tuple[dict[str, np.ndarray], dict]:
    """Match training question and label counts while varying test-section exposure."""
    train, test = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
    texts = [row["question_bn"] for row in probes]
    labels = [set(row["gold_provision_ids"]) for row in probes]
    test_sections = set().union(*(labels[i] for i in test))
    overlap = import_script("question_overlap", "109_close_questions_removed.py").text_overlap
    near_copy = (overlap([texts[i] for i in test], [texts[i] for i in train]) >= NEAR_DUPLICATE_JACCARD).any(axis=0)
    test_text = {light(texts[i]).casefold() for i in test}
    duplicate = near_copy | np.array([light(texts[i]).casefold() in test_text for i in train])
    eligible = train[~duplicate]
    rng = np.random.default_rng([seed, fold])
    disjoint, with_overlap = [], []
    for cardinality in sorted({len(labels[i]) for i in eligible}):
        clean = rng.permutation(np.array([i for i in eligible if len(labels[i]) == cardinality and not labels[i] & test_sections], dtype=int))
        shared = rng.permutation(np.array([i for i in eligible if len(labels[i]) == cardinality and labels[i] & test_sections], dtype=int))
        swaps = min(len(shared), (len(clean) + 1) // 2)
        disjoint.extend(clean)
        with_overlap.extend(np.concatenate((shared[:swaps], clean[swaps:])))
    if not disjoint or disjoint == with_overlap:
        raise ValueError(f"Fold {fold}: too few eligible rows for a matched section comparison")
    arms = {name: np.array(rows, dtype=int) for name, rows in zip(SECTION_POOLS, (disjoint, with_overlap))}
    shared_sections = set().union(*(labels[i] for i in with_overlap)) & test_sections
    report = {"fold": fold, "test_questions": len(test), "excluded_near_duplicate_train_questions": int(duplicate.sum()),
              "questions_per_arm": len(disjoint), "positive_pairs_per_arm": sum(len(labels[i]) for i in disjoint),
              "swapped_questions": int(np.count_nonzero(arms[SECTION_POOLS[0]] != arms[SECTION_POOLS[1]])),
              "test_questions_with_exposed_section": sum(bool(labels[i] & shared_sections) for i in test)}
    return arms, report


def training_set(d, pool: str, fold: int, size: int, draw: int = 0, section_rows: np.ndarray | None = None) -> tuple[list[str], np.ndarray, list[list[int]]]:
    """Question texts, their frozen vectors and their section rows."""
    questions = [p["question_bn"] for p in d.probes]
    if pool == "real" or section_rows is not None:
        rows = np.flatnonzero(d.folds != fold) if section_rows is None else section_rows
        return [questions[i] for i in rows], d.queries[rows], [d.gold[i].tolist() for i in rows]
    demand, wording = pool.split("/")
    sections, chosen = d.draw(DEMAND[demand], draw, (fold,), size)
    side, rows = chosen[wording]
    texts = questions if wording == "citizen" else d.synthetic_texts
    return [texts[i] for i in rows], side.vectors[rows], [[g] for g in sections]


def finetune(args, texts: list[str], answers: list[list[int]], target: np.ndarray, test: list[str], seed: int) -> dict[int, np.ndarray]:
    """Vectors of the test questions after each checkpoint."""
    import torch
    from sentence_transformers import SentenceTransformer

    torch.manual_seed(seed)
    model = SentenceTransformer(MODEL, revision=REVISION, device=args.device)
    model.max_seq_length = 512
    layers = model[0].auto_model.encoder.layer
    for p in model.parameters():
        p.requires_grad = False
    for layer in layers[len(layers) - args.train_layers:]:
        for p in layer.parameters():
            p.requires_grad = True
    weights = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(weights, lr=args.lr, weight_decay=0.01)
    last = max(args.steps)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda i: min(1.0, (i + 1) / max(1, last // 10)))
    documents = torch.tensor(target, device=args.device)
    mixed = args.device == "cuda" and torch.cuda.is_bf16_supported()
    rng = np.random.default_rng(seed)
    order: list[int] = []
    out = {}
    for step in range(1, last + 1):
        model.train()
        if len(order) < args.batch:
            order += rng.permutation(len(texts)).tolist()
        batch, order = order[: args.batch], order[args.batch:]
        features = {k: v.to(args.device) for k, v in model.tokenize([light(texts[i]) for i in batch]).items() if hasattr(v, "to")}
        with torch.autocast(args.device, dtype=torch.bfloat16 if mixed else torch.float32, enabled=mixed):
            q = torch.nn.functional.normalize(model(features)["sentence_embedding"].float(), dim=-1)
        log_probability = torch.log_softmax(q @ documents.T / args.temperature, dim=-1)
        loss = -torch.stack([row[answers[i]].mean() for row, i in zip(log_probability, batch)]).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(weights, 1.0)
        optimizer.step()
        schedule.step()
        if step in args.steps:
            model.eval()
            out[step] = model.encode([light(t) for t in test], batch_size=32, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
            print(f"      step {step}: loss {loss.item():.3f}", flush=True)
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-id", default="finetuned_query_encoder_v1")
    parser.add_argument("--pools", nargs="+", choices=POOLS + SECTION_POOLS, default=list(POOLS))
    parser.add_argument("--steps", nargs="+", type=int, default=[50, 100, 200, 400], help="checkpoints to score")
    parser.add_argument("--headline", type=int, default=200)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--train-layers", type=int, default=12, help="of 24; lower it if memory runs out")
    parser.add_argument("--seed", type=int, default=0, help="another seed also draws other training pairs; use a new --run-id")
    parser.add_argument("--device", default="cuda")
    preview = parser.add_mutually_exclusive_group()
    preview.add_argument("--smoke", action="store_true", help="two training steps on synthetic inputs on a CPU")
    preview.add_argument("--design-only", action="store_true", help="record the matched section design without loading an encoder or scoring")
    args = parser.parse_args()
    if args.smoke:
        args.device, args.steps, args.batch, args.train_layers = "cpu", [1, 2], 2, 1
        target = np.eye(3, 1024, dtype=np.float32)
        result = finetune(args, ["দোকানে কাজ করি", "আমি ভাড়া দিই", "আমি একটি বই কিনেছি"], [[0], [1], [2]],
                          target, ["আমি কাজ করি", "আমি বই কিনেছি"], seed=args.seed)
        if any(v.shape != (2, 1024) or not np.isfinite(v).all() for v in result.values()):
            raise ValueError("Smoke test returned invalid query vectors")
        print("Synthetic smoke test finished; nothing written")
        return
    if args.headline not in args.steps:
        parser.error("--headline must be one of --steps")
    out_path = Path("results/runs") / f"{args.run_id}.json"
    if out_path.exists():
        raise FileExistsError(f"Frozen output exists: {out_path}. Choose a new --run-id.")

    pairs = import_script("wording_or_demand", "101_wording_or_demand.py")
    settings = {k: v for k, v in vars(args).items() if k not in ("smoke", "design_only", "run_id")}
    design, selected = [], {}
    if args.design_only or set(args.pools) & set(SECTION_POOLS):
        probes = pairs.read_jsonl(pairs.PROBES)
        folds = group_folds([p["qid"].rsplit("_", 1)[0] for p in probes])
        for fold in range(5):
            selected[fold], report = section_training_rows(probes, folds, fold, args.seed)
            design.append(report)
        print("Section exposure design:", design, flush=True)
    if args.design_only:
        result = json.dumps({"run_id": args.run_id, "script": "scripts/104_finetune_query_encoder.py",
                             "status": "design_only_no_scores", "seed": args.seed, "near_duplicate_jaccard": NEAR_DUPLICATE_JACCARD,
                             "probes_sha256": hashlib.sha256(pairs.PROBES.read_bytes()).hexdigest(), "folds": design}, indent=2)
        with out_path.open("x", encoding="utf-8") as fh:
            fh.write(result + "\n")
        return
    d = pairs.DharaPairs()
    target, n, size = d.index.centroids(), len(d.probes), d.flat_size()
    zero = d.index.evaluate(d.queries, d.gold)
    cache, started = Path("models/finetuned_query") / args.run_id, time.time()
    cache_manifest = cache / "manifest.json"
    manifest = {"model": MODEL, "revision": REVISION, "settings": settings, "design": design,
                "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "probes_sha256": hashlib.sha256(pairs.PROBES.read_bytes()).hexdigest()}
    if cache.exists():
        if not cache_manifest.is_file() or json.loads(cache_manifest.read_text(encoding="utf-8")) != manifest:
            raise ValueError(f"Incompatible training cache {cache}. Choose a new --run-id.")
    else:
        cache.mkdir(parents=True)
        cache_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    scores = {pool: {f"{kind}{v}": {m: np.zeros(n) for m in METRICS} for kind in ("closed_form", *(f"step{s}" for s in args.steps)) for v in ("", "+votes")} for pool in args.pools}
    for pool in args.pools:
        for fold in range(5):
            test = np.flatnonzero(d.folds == fold)
            texts, frozen, answers = training_set(d, pool, fold, size, args.seed, selected.get(fold, {}).get(pool))
            adapter = AnsweredQuestionAdapter.fit(frozen, answers, target)
            votes = adapter.votes(d.queries[test])
            vectors = {"closed_form": adapter.transform(d.queries[test])}
            paths = {s: cache / f"{pool.replace('/', '_')}_fold{fold}_step{s}.npy" for s in args.steps}
            if all(p.exists() for p in paths.values()):
                vectors |= {f"step{s}": np.load(p) for s, p in paths.items()}
            else:
                print(f"{pool}, fold {fold}: {len(texts)} questions, {time.time() - started:.0f} s so far", flush=True)
                tuned = finetune(args, texts, answers, target, [d.probes[i]["question_bn"] for i in test], seed=100 * args.seed + fold)
                vectors |= {f"step{s}": v for s, v in tuned.items()}
                for s, v in tuned.items():
                    temporary = paths[s].with_suffix(".tmp.npy")
                    np.save(temporary, v)
                    temporary.replace(paths[s])
            for kind, v in vectors.items():
                parts = d.index.evaluate_many(v, [d.gold[i] for i in test], {"": 0.0, "+votes": votes}, with_acts=False)
                for suffix, part in parts.items():
                    for m in METRICS:
                        scores[pool][kind + suffix][m][test] = part[m]
    head = f"step{args.headline}"
    results = {pool: {name: {m: {"value": cluster_interval(v[m], d.case), "minus_zero_shot": cluster_interval(v[m] - zero[m], d.case),
                                 "minus_closed_form": cluster_interval(v[m] - by["closed_form" + ("+votes" if "+" in name else "")][m], d.case)} for m in REPORTED}
                     for name, v in by.items()} for pool, by in scores.items()}
    for pool, by in results.items():
        for name, r in by.items():
            h = r["hit10"]
            print(f"{pool:18s} {name:24s} Hit@10 {h['value']['mean']:.3f} ({h['minus_zero_shot']['mean']:+.3f} {h['minus_zero_shot']['ci95']})  minus closed form {h['minus_closed_form']['mean']:+.3f} {h['minus_closed_form']['ci95']}")
    effects = {}
    if set(POOLS[1:]) <= set(args.pools):
        for m in REPORTED:
            a, b, c, e = (scores[p][head][m] for p in ("natural/citizen", "natural/synthetic", "flat/citizen", "flat/synthetic"))
            demand, wording = (a + b - c - e) / 2, (a + c - b - e) / 2
            effects[m] = {k: cluster_interval(x, d.case) for k, x in (("demand", demand), ("wording", wording), ("demand_minus_wording", demand - wording))}
        print("fine-tuned encoder, main effects:", effects["hit10"])
    section_effect = {}
    if set(SECTION_POOLS) <= set(args.pools):
        disjoint, exposed = (scores[p][head] for p in SECTION_POOLS)
        section_effect = {m: cluster_interval(exposed[m] - disjoint[m], d.case) for m in REPORTED}
    report = {
        "run_id": args.run_id, "script": "scripts/104_finetune_query_encoder.py", "status": "exploratory",
        "model": {"name": MODEL, "revision": REVISION}, "settings": settings, "headline": head,
        "interval": "95% percentile bootstrap over source cases, 10,000 draws; differences are paired",
        "results": results, "effects_at_headline": effects,
        "matched_section_design": design, "section_overlap_minus_disjoint_at_headline": section_effect,
        "per_query": [{"qid": p["qid"], "zero_shot": float(zero["hit10"][i]), **{f"{pool}/{name}": float(v["hit10"][i]) for pool, by in scores.items() for name, v in by.items()}} for i, p in enumerate(d.probes)],
        "seconds": round(time.time() - started),
    }
    with out_path.open("x", encoding="utf-8", newline="\n") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=1)
    print(f"wrote {out_path} after {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
