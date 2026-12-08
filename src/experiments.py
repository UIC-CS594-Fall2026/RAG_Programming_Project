"""Fusion experiments. Embeds each example once, caches the top-DEPTH candidates from the
image, question+answer text and question-only text collections, then scores many fusion
variants offline from those cached lists.

Choose settings on validation; run the test split once with the chosen variant.
"""
import argparse
import json
import pickle
from pathlib import Path

from datasets import load_dataset
from qdrant_client import QdrantClient

from .config import IMAGE_COLLECTION, QDRANT_URL, TEXT_COLLECTION
from .encoder import get_encoder
from .evaluate import YESNO, calculate_metrics, normalize
from .vector_store import search_collection

QONLY_COLLECTION = "pathrag_text_question_only"
DEPTH = 20
RRF_C = 60


def wrrf(weighted_lists, k=5):
    """Weighted RRF over (weight, [candidate dicts]) lists, dedup by record_id."""
    scores, recs = {}, {}
    for weight, cands in weighted_lists:
        for rank, c in enumerate(cands, start=1):
            scores[c["record_id"]] = scores.get(c["record_id"], 0) + weight / (RRF_C + rank)
            recs.setdefault(c["record_id"], c)
    ranked = sorted(scores, key=lambda r: scores[r], reverse=True)[:k]
    return [recs[r] for r in ranked]


def variants(c):
    qa, q, img = c["qa"], c["q"], c["img"]
    v = {
        "text_qa": qa[:5],
        "text_q": q[:5],
        "text_hybrid(qa+q)": wrrf([(1, qa), (1, q)]),
        "image": img[:5],
        "mm_equal(q+img)": wrrf([(1, q), (1, img)]),
        "mm_equal(qa+q+img)": wrrf([(1, qa), (1, q), (1, img)]),
    }
    for w in (1.5, 2, 3, 5):
        v[f"mm_w{w}(q + {w}*img)"] = wrrf([(1, q), (w, img)])
        v[f"mm_w{w}(hyb + {w}*img)"] = wrrf([(0.5, qa), (0.5, q), (w, img)])
    return v


def collect(split, limit, cache):
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    dataset = load_dataset("flaviagiammarino/path-vqa", split=split)
    if limit:
        dataset = dataset.select(range(min(limit, len(dataset))))
    encoder, client = get_encoder(), QdrantClient(url=QDRANT_URL, timeout=60)
    rows = []
    for i, row in enumerate(dataset):
        question, answer = str(row["question"]).strip(), str(row["answer"]).strip()
        if row["image"] is None or not question or not answer:
            raise RuntimeError(f"invalid row {i}")  # no silent skips
        qvec, ivec = encoder.encode_text(question), encoder.encode_image(row["image"])
        slim = lambda res: [{"record_id": r["record_id"], "answer": r["answer"]} for r in res]
        rows.append({
            "answer": answer,
            "qa": slim(search_collection(client, TEXT_COLLECTION, qvec, DEPTH)),
            "q": slim(search_collection(client, QONLY_COLLECTION, qvec, DEPTH)),
            "img": slim(search_collection(client, IMAGE_COLLECTION, ivec, DEPTH)),
        })
        if (i + 1) % 500 == 0:
            print(f"  collected {i + 1}/{len(dataset)}", flush=True)
    cache.write_bytes(pickle.dumps(rows))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--only", nargs="*", help="Score only these variant names (use for test).")
    args = parser.parse_args()

    out = Path("evaluation_results")
    out.mkdir(exist_ok=True)
    rows = collect(args.split, args.limit, out / f"candidates_{args.split}.pkl")

    keys = ("hit_at_k", "precision_at_k", "mrr", "ndcg_at_k")
    agg = {}
    for row in rows:
        qtype = "yesno" if normalize(row["answer"]) in YESNO else "open"
        for name, results in variants(row).items():
            if args.only and name not in args.only:
                continue
            m = calculate_metrics(results, row["answer"], 5, 0.5)
            for grp in ("overall", qtype):
                a = agg.setdefault(name, {}).setdefault(grp, {"n": 0, **{k: 0.0 for k in keys}})
                a["n"] += 1
                for k in keys:
                    a[k] += m[k]
    summary = {n: {g: {k: (v / a["n"] if k != "n" else v) for k, v in a.items()}
                   for g, a in groups.items()} for n, groups in agg.items()}
    (out / f"experiments_{args.split}.json").write_text(json.dumps(summary, indent=2))

    print(f"\n{args.split}: n={len(rows)}  (Hit@5 / MRR / nDCG@5)")
    print(f"{'variant':26s} {'OPEN hit  mrr  ndcg':>24s} {'YES/NO hit  mrr':>20s} {'ALL hit  mrr':>16s}")
    for name, g in summary.items():
        o, y, a = g["open"], g["yesno"], g["overall"]
        print(f"{name:26s} {o['hit_at_k']:10.3f}{o['mrr']:6.3f}{o['ndcg_at_k']:6.3f}"
              f" {y['hit_at_k']:10.3f}{y['mrr']:6.3f} {a['hit_at_k']:8.3f}{a['mrr']:6.3f}")


if __name__ == "__main__":
    main()
