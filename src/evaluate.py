"""Evaluate text-only, image-only and multimodal (RRF) retrieval on PathVQA.

Relevance definition
--------------------
A retrieved record is relevant to a query if its stored answer is a soft match for the
reference answer: token-F1 >= --f1-threshold (default 0.5) after normalisation.
All questions are evaluated by default (--subset all) and results are reported overall and
separately for open-ended and yes/no questions. Yes/no matches (~50% of PathVQA) happen by
chance and measure answer overlap, not evidence quality, so read them against a ~50% baseline.

Failure policy
--------------
Nothing is skipped silently. Invalid rows are counted per reason in the summary.
Any retrieval/encoding exception aborts the run. Generation failures are recorded
per example (generation_error) and counted; they are never scored as answers.
"""
import argparse
import csv
import json
import math
import re
import time
from collections import Counter
from pathlib import Path

from datasets import load_dataset

from .config import IMAGE_COLLECTION, TEXT_COLLECTION
from .encoder import get_encoder
from .generation import generate_answer
from .vector_store import get_client, search_collection

MODES = ["text_only", "image_only", "multimodal"]
YESNO = {"yes", "no"}


def normalize(text):
    text = str(text).lower().strip()
    text = re.sub(r"[^\w\s]", "", text)
    return " ".join(text.split())


def token_f1(prediction, reference):
    pred, ref = normalize(prediction).split(), normalize(reference).split()
    if not pred or not ref:
        return float(pred == ref)
    overlap = sum((Counter(pred) & Counter(ref)).values())
    if overlap == 0:
        return 0.0
    precision, recall = overlap / len(pred), overlap / len(ref)
    return 2 * precision * recall / (precision + recall)


def reciprocal_rank_fusion(text_results, image_results, k=5, rrf_constant=60):
    """Combine text and image rankings using the shared record_id."""
    scores, records = {}, {}
    for results in (text_results, image_results):
        for rank, record in enumerate(results, start=1):
            rid = record["record_id"]
            scores[rid] = scores.get(rid, 0) + 1 / (rrf_constant + rank)
            records.setdefault(rid, record)
    ranked = sorted(scores, key=lambda rid: scores[rid], reverse=True)[:k]
    return [dict(records[rid], rrf_score=scores[rid]) for rid in ranked]


def calculate_metrics(results, reference_answer, k, threshold):
    relevant = [
        1 if token_f1(r.get("answer", ""), reference_answer) >= threshold else 0
        for r in results[:k]
    ]
    rr = next((1 / rank for rank, rel in enumerate(relevant, 1) if rel), 0.0)
    dcg = sum(rel / math.log2(rank + 1) for rank, rel in enumerate(relevant, 1))
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, sum(relevant) + 1))
    return {
        "hit_at_k": int(any(relevant)),
        "precision_at_k": sum(relevant) / k,
        "mrr": rr,
        "ndcg_at_k": dcg / ideal if ideal else 0.0,
    }


def timed(fn, *args, **kwargs):
    start = time.perf_counter()
    out = fn(*args, **kwargs)
    return out, time.perf_counter() - start


def run_example(question, image, client, encoder, k):
    """Embed once, then produce results for all three modes with per-stage latency."""
    qvec, t_q = timed(encoder.encode_text, question)
    ivec, t_i = timed(encoder.encode_image, image)
    text_res, t_ts = timed(search_collection, client, TEXT_COLLECTION, qvec, k)
    image_res, t_is = timed(search_collection, client, IMAGE_COLLECTION, ivec, k)
    fused, t_f = timed(reciprocal_rank_fusion, text_res, image_res, k)
    return {
        "text_only": (text_res, {"embed": t_q, "search": t_ts}),
        "image_only": (image_res, {"embed": t_i, "search": t_is}),
        "multimodal": (fused, {"embed": t_q + t_i, "search": t_ts + t_is + t_f}),
    }


def select_rows(dataset, subset, stats):
    for idx, row in enumerate(dataset):
        question = str(row["question"]).strip()
        answer = str(row["answer"]).strip()
        if row["image"] is None:
            stats["skipped_no_image"] += 1
        elif not question or not answer:
            stats["skipped_empty_text"] += 1
        elif subset == "open" and normalize(answer) in YESNO:
            stats["excluded_yesno"] += 1
        elif subset == "yesno" and normalize(answer) not in YESNO:
            stats["excluded_open"] += 1
        else:
            yield idx, question, answer, row["image"]


def main():
    parser = argparse.ArgumentParser(description="Evaluate PathRAG retrieval modes.")
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--limit", type=int, default=200,
                        help="Max evaluated examples after filtering; 0 means all.")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--subset", choices=["open", "yesno", "all"], default="all")
    parser.add_argument("--f1-threshold", type=float, default=0.5)
    parser.add_argument("--with-generation", action="store_true")
    args = parser.parse_args()

    print(f"Loading PathVQA {args.split} split...")
    dataset = load_dataset("flaviagiammarino/path-vqa", split=args.split)
    encoder, client = get_encoder(), get_client()

    stats = Counter()
    rows, per_mode = [], {m: [] for m in MODES}

    for idx, question, answer, image in select_rows(dataset, args.subset, stats):
        if args.limit and stats["evaluated"] >= args.limit:
            break
        outputs = run_example(question, image, client, encoder, args.k)  # errors propagate
        stats["evaluated"] += 1

        for mode in MODES:
            results, lat = outputs[mode]
            m = calculate_metrics(results, answer, args.k, args.f1_threshold)
            rec = {
                "query_index": idx, "mode": mode,
                "qtype": "yesno" if normalize(answer) in YESNO else "open",
                "question": question,
                "reference_answer": answer,
                "retrieved_answers": " | ".join(r.get("answer", "") for r in results),
                **m,
                "embed_latency_s": lat["embed"], "search_latency_s": lat["search"],
                "retrieval_latency_s": lat["embed"] + lat["search"],
                "generated_answer": "", "generation_error": "",
                "generation_exact_match": "", "generation_f1": "", "generation_latency_s": "",
            }
            if args.with_generation:
                try:
                    gen, t_g = timed(generate_answer, question, results)
                    rec.update(generated_answer=gen, generation_latency_s=t_g,
                               generation_exact_match=int(normalize(gen) == normalize(answer)),
                               generation_f1=token_f1(gen, answer))
                except Exception as exc:  # recorded and counted, never scored
                    rec["generation_error"] = f"{type(exc).__name__}: {exc}"
                    stats[f"generation_errors_{mode}"] += 1
            rows.append(rec)
            per_mode[mode].append(rec)

    if not stats["evaluated"]:
        raise SystemExit("No examples evaluated; check the dataset/subset filters.")

    def mean(recs, key):
        vals = [r[key] for r in recs if r[key] != ""]
        return sum(vals) / len(vals) if vals else None

    def summarize(recs):
        s = {k: mean(recs, k) for k in (
            "hit_at_k", "precision_at_k", "mrr", "ndcg_at_k",
            "embed_latency_s", "search_latency_s", "retrieval_latency_s")}
        if args.with_generation:
            for k in ("generation_exact_match", "generation_f1", "generation_latency_s"):
                s[k] = mean(recs, k)
        s["evaluated_examples"] = len(recs)
        return s

    summary = {"config": vars(args), "counts": dict(stats), "modes": {}}
    for mode, recs in per_mode.items():
        groups = {"overall": recs}
        for qtype in ("open", "yesno"):
            subset_recs = [r for r in recs if r["qtype"] == qtype]
            if subset_recs:
                groups[qtype] = subset_recs
        summary["modes"][mode] = {name: summarize(g) for name, g in groups.items()}
        for name, g in summary["modes"][mode].items():
            print(f"\n{mode} [{name}]" + (" (yes/no chance baseline ~50%)" if name == "yesno" else ""))
            for key, val in g.items():
                print(f"  {key}: {val:.4f}" if isinstance(val, float) else f"  {key}: {val}")

    out = Path("evaluation_results")
    out.mkdir(exist_ok=True)
    tag = f"{args.split}_{args.subset}"
    with open(out / f"{tag}_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (out / f"{tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nCounts: {dict(stats)}\nSaved to {out / tag}_*.csv/json")


if __name__ == "__main__":
    main()
