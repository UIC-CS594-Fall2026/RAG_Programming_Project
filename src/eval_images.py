"""Evaluate image-level retrieval (the deployed retrieval in src/retrieval.py).

For every question of a split, Qdrant returns the top CANDIDATE_DEPTH distinct training images by
image similarity and by best-matching training question (grouped search on image_id). Rankings are
cached, then fusion variants are scored offline.

A retrieved image is relevant when any of its Q/A rows has an answer with token F1 >= 0.5 against
the reference answer, the same relevance rule as the row-level experiments. `exact_hit` is a
stricter check: the normalised reference equals one of the image's answers.

Choose settings on validation; run test once.
    python -m src.eval_images --split validation
    python -m src.eval_images --split test
Output: evaluation_results/image_level_<split>.json
"""
import argparse
import hashlib
import json
import math
import pickle
import random
from pathlib import Path

from datasets import load_dataset
from qdrant_client import QdrantClient

from .config import (CANDIDATE_DEPTH, IMAGE_COLLECTION, MAX_IMAGE_GAP, QDRANT_URL,
                     QUESTION_COLLECTION)
from .encoder import get_encoder
from .evaluate import YESNO, normalize, token_f1
from .retrieval import fuse, fuse_rescored, rank_images, score_images

K = 5
WEIGHTS = (1.0, 1.5, 2.0, 3.0, 5.0)


def collect(split, cache):
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    dataset = load_dataset("flaviagiammarino/path-vqa", split=split)
    encoder, client = get_encoder(), QdrantClient(url=QDRANT_URL, timeout=120)
    by_image, by_question, rows = {}, {}, []
    for i, row in enumerate(dataset):
        question, answer = str(row["question"]).strip(), str(row["answer"]).strip()
        h = hashlib.md5(row["image"].convert("RGB").tobytes()).hexdigest()
        if h not in by_image:
            by_image[h] = rank_images(client, IMAGE_COLLECTION, encoder.encode_image(row["image"]))
        if question not in by_question:
            by_question[question] = rank_images(client, QUESTION_COLLECTION,
                                                encoder.encode_text(question))
        rows.append({"question": question, "answer": answer, "image_hash": h})
        if (i + 1) % 500 == 0:
            print(f"  collected {i + 1}/{len(dataset)}", flush=True)
    data = {"rows": rows, "image_rank": by_image, "question_rank": by_question}
    cache.write_bytes(pickle.dumps(data))
    return data


def collect_rescored(split, data, cache):
    """Score every candidate image (union of both top-CANDIDATE_DEPTH lists) by both signals."""
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    dataset = load_dataset("flaviagiammarino/path-vqa", split=split)
    encoder, client = get_encoder(), QdrantClient(url=QDRANT_URL, timeout=120)
    image_vec, question_vec, scores = {}, {}, []
    for i, (row, meta) in enumerate(zip(dataset, data["rows"])):
        h, question = meta["image_hash"], meta["question"]
        if h not in image_vec:
            image_vec[h] = encoder.encode_image(row["image"])
        if question not in question_vec:
            question_vec[question] = encoder.encode_text(question)
        cands = sorted({i for i, _ in data["image_rank"][h]} |
                       {i for i, _ in data["question_rank"][question]})
        scores.append((score_images(client, IMAGE_COLLECTION, image_vec[h], cands),
                       score_images(client, QUESTION_COLLECTION, question_vec[question], cands)))
        if (i + 1) % 500 == 0:
            print(f"  rescored {i + 1}/{len(dataset)}", flush=True)
    cache.write_bytes(pickle.dumps(scores))
    return scores


def image_answers(client):
    answers, offset = {}, None
    while True:
        batch, offset = client.scroll(QUESTION_COLLECTION, limit=2000, offset=offset,
                                      with_payload=["image_id", "answer"])
        for p in batch:
            answers.setdefault(p.payload["image_id"], []).append(p.payload["answer"])
        if offset is None:
            return answers


def metrics(image_ids, reference, answers):
    rel = [int(any(token_f1(a, reference) >= 0.5 for a in answers[i])) for i in image_ids[:K]]
    ref = normalize(reference)
    exact = int(any(ref in {normalize(a) for a in answers[i]} for i in image_ids[:K]))
    dcg = sum(r / math.log2(n + 1) for n, r in enumerate(rel, 1))
    ideal = sum(1 / math.log2(n + 1) for n in range(1, sum(rel) + 1))
    return {"hit_at_5": int(any(rel)), "precision_at_5": sum(rel) / K,
            "mrr": next((1 / n for n, r in enumerate(rel, 1) if r), 0.0),
            "ndcg_at_5": dcg / ideal if ideal else 0.0, "exact_hit": exact}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--rescore", action="store_true",
                        help="Also score rescored fusion: every candidate scored by both signals.")
    args = parser.parse_args()
    out = Path("evaluation_results")
    out.mkdir(exist_ok=True)
    data = collect(args.split, out / f"image_candidates_{args.split}.pkl")
    rescored = (collect_rescored(args.split, data, out / f"image_rescored_{args.split}.pkl")
                if args.rescore else None)
    answers = image_answers(QdrantClient(url=QDRANT_URL, timeout=120))
    all_images = sorted(answers)
    rng = random.Random(0)

    agg = {}
    for n, row in enumerate(data["rows"]):
        img = data["image_rank"][row["image_hash"]]
        q = data["question_rank"][row["question"]]
        ids = lambda fused: [f["image_id"] for f in fused]
        variants = {
            "random 5 images": rng.sample(all_images, K),
            "question only": [i for i, _ in q[:K]],
            "image only": [i for i, _ in img[:K]],
        }
        for w in WEIGHTS:
            variants[f"fusion, image weight {w}"] = ids(fuse([("question", 1.0, q),
                                                             ("image", w, img)], K))
            if rescored:
                image_scores, question_scores = rescored[n]
                variants[f"rescored fusion, image weight {w}"] = ids(
                    fuse_rescored(image_scores, question_scores, w, K))
                # Deployed: candidates far below the best image match are dropped first.
                best = max(image_scores.values())
                keep = {i for i, v in image_scores.items() if v >= best - MAX_IMAGE_GAP}
                variants[f"rescored + image gate, image weight {w}"] = ids(fuse_rescored(
                    {i: image_scores[i] for i in keep},
                    {i: v for i, v in question_scores.items() if i in keep}, w, K))
                pool = {i for i, _ in img}  # image candidates only, question re-ranks them
                variants[f"rescored image pool, image weight {w}"] = ids(fuse_rescored(
                    {i: v for i, v in image_scores.items() if i in pool},
                    {i: v for i, v in question_scores.items() if i in pool}, w, K))
        qtype = "yesno" if normalize(row["answer"]) in YESNO else "open"
        for name, image_ids in variants.items():
            m = metrics(image_ids, row["answer"], answers)
            for group in ("overall", qtype):
                a = agg.setdefault(name, {}).setdefault(group, {"n": 0})
                a["n"] += 1
                for key, value in m.items():
                    a[key] = a.get(key, 0.0) + value
    summary = {"split": args.split, "k": K, "candidate_depth": CANDIDATE_DEPTH, "variants": {
        name: {g: {k: (v if k == "n" else v / a["n"]) for k, v in a.items()}
               for g, a in groups.items()} for name, groups in agg.items()}}
    (out / f"image_level_{args.split}{'_rescored' if args.rescore else ''}.json").write_text(json.dumps(summary, indent=2))

    print(f"\n{args.split}: {len(data['rows'])} questions, image-level, k = {K}")
    print(f"{'variant':28s} {'open: hit  exact  mrr  ndcg  p@5':>36s}   {'yes/no hit':>10s}  {'all hit':>7s}")
    for name, g in summary["variants"].items():
        o, y, a = g["open"], g["yesno"], g["overall"]
        print(f"{name:28s} {o['hit_at_5']:9.3f}{o['exact_hit']:7.3f}{o['mrr']:6.3f}"
              f"{o['ndcg_at_5']:6.3f}{o['precision_at_5']:6.3f}   {y['hit_at_5']:10.3f}  {a['hit_at_5']:7.3f}")


if __name__ == "__main__":
    main()
