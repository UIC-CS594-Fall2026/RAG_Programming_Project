"""Image-level retrieval.

The unit of retrieval is a training image together with all of its PathVQA question/answer pairs
(about 7.6 per image). Rows of the same image share an image_id payload field (src/add_image_ids.py).

- image query:    Qdrant grouped search over pathrag_images, one hit per image_id, so the top k are
                  k different images ranked by image similarity.
- question query: grouped search over the question-only index, ranking images by their best
                  matching training question.
- both:           rescored fusion: candidates from both lists are scored by both signals, images
                  far below the best image match are dropped (MAX_IMAGE_GAP), and the two
                  rankings are fused with RRF (weights chosen on validation; src/eval_images.py).

check_evidence decides whether the evidence is good enough to answer from at all.

Each returned image carries all of its rows, ordered by similarity to the user's question.
"""
import re

from qdrant_client import models

from .config import (
    CANDIDATE_DEPTH, IMAGE_COLLECTION, IMAGE_WEIGHT, MAX_IMAGE_GAP, MIN_IMAGE_SIMILARITY,
    MIN_QUESTION_SIMILARITY, QUESTION_COLLECTION, RRF_CONSTANT,
)
from .encoder import get_encoder


def rank_images(client, collection, vector, depth=CANDIDATE_DEPTH):
    """Distinct images ranked by their best-matching point: [(image_id, score), ...]."""
    result = client.query_points_groups(
        collection_name=collection, query=vector, group_by="image_id",
        limit=depth, group_size=1, with_payload=False,
    )
    return [(int(group.id), float(group.hits[0].score)) for group in result.groups]


def score_images(client, collection, vector, image_ids):
    """Best similarity of each given image in a collection: {image_id: score}.

    A grouped search restricted to the candidate images with a payload filter, so every candidate
    gets a score even when it was outside the other list's top results.
    """
    result = client.query_points_groups(
        collection_name=collection, query=vector, group_by="image_id",
        limit=len(image_ids), group_size=1, with_payload=False,
        query_filter=models.Filter(must=[models.FieldCondition(
            key="image_id", match=models.MatchAny(any=list(image_ids)))]),
    )
    return {int(group.id): float(group.hits[0].score) for group in result.groups}


def tie_aware_ranking(scores):
    """[(image_id, score), ...] best first. Equal scores (to 4 decimals) share a rank, so a
    generic question that matches many images equally well does not favour some of them."""
    ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    ranks, previous, rank = [], None, 0
    for position, (image_id, score) in enumerate(ordered, start=1):
        if previous is None or round(score, 4) != previous:
            rank, previous = position, round(score, 4)
        ranks.append((image_id, score, rank))
    return ranks


def fuse_rescored(image_scores, question_scores, image_weight, top_k):
    """Weighted RRF over the same candidate set, each candidate scored by both signals."""
    fused, info = {}, {}
    for source, weight, scores in (("question", 1.0, question_scores),
                                   ("image", image_weight, image_scores)):
        for image_id, score, rank in tie_aware_ranking(scores):
            fused[image_id] = fused.get(image_id, 0.0) + weight / (RRF_CONSTANT + rank)
            entry = info.setdefault(image_id, {"sources": []})
            entry[f"{source}_score"] = score
    ranked = sorted(fused, key=lambda i: fused[i], reverse=True)[:top_k]
    return [dict(info[i], image_id=i, rrf_score=fused[i]) for i in ranked]


def fuse(weighted_rankings, top_k):
    """Weighted RRF over (source, weight, [(image_id, score), ...]) lists."""
    fused, info = {}, {}
    for source, weight, ranking in weighted_rankings:
        for rank, (image_id, score) in enumerate(ranking, start=1):
            fused[image_id] = fused.get(image_id, 0.0) + weight / (RRF_CONSTANT + rank)
            entry = info.setdefault(image_id, {"sources": []})
            entry["sources"].append(source)
            entry[f"{source}_score"] = score
    ranked = sorted(fused, key=lambda i: fused[i], reverse=True)[:top_k]
    return [dict(info[i], image_id=i, rrf_score=fused[i]) for i in ranked]


def fetch_records(client, image_ids, question_vector=None):
    """All training rows of the given images, grouped by image_id.

    With a question vector, each image's rows are ordered by similarity to the question.
    """
    points, offset = [], None
    while True:
        batch, offset = client.scroll(
            collection_name=QUESTION_COLLECTION,
            scroll_filter=models.Filter(must=[models.FieldCondition(
                key="image_id", match=models.MatchAny(any=list(image_ids)))]),
            limit=256, offset=offset, with_payload=True,
            with_vectors=question_vector is not None,
        )
        points += batch
        if offset is None:
            break
    by_image = {}
    for p in points:
        rec = {"record_id": p.payload["record_id"], "question": p.payload["question"],
               "answer": p.payload["answer"]}
        if question_vector is not None:
            rec["question_score"] = float(sum(a * b for a, b in zip(p.vector, question_vector)))
        by_image.setdefault(p.payload["image_id"], []).append(rec)
    for recs in by_image.values():
        recs.sort(key=lambda r: (-r.get("question_score", 0.0), r["record_id"]))
    return by_image


# Questions about what an image shows cannot be answered without the image.
IMAGE_DEPENDENT = re.compile(r"\b(present|shows?|shown|this (image|picture|slide|section|photo))\b",
                             re.IGNORECASE)


def check_evidence(question_ranking, image_ranking, question=""):
    """Decide whether the retrieved evidence is good enough to answer from.

    - With an image: the best image match must reach MIN_IMAGE_SIMILARITY. Below it, the image does
      not resemble anything in the knowledge base (a non-pathology photo, a new kind of diagram).
    - Text only: the question must be specific, and a training question must reach
      MIN_QUESTION_SIMILARITY. A question is generic when every image in the question top
      CANDIDATE_DEPTH shares the top score: it was asked about many images ("what is present?"),
      so without an image it has no single answer.
    """
    check = {"answerable": True, "reason": ""}
    if image_ranking:
        check["best_image_similarity"] = image_ranking[0][1]
    if question_ranking:
        top = round(question_ranking[0][1], 4)
        check["best_question_similarity"] = question_ranking[0][1]
        check["generic_question"] = (len(question_ranking) >= CANDIDATE_DEPTH and
                                     all(round(s, 4) == top for _, s in question_ranking))
    if image_ranking:
        if image_ranking[0][1] < MIN_IMAGE_SIMILARITY:
            check.update(answerable=False, reason=(
                "This image does not look like anything in the pathology knowledge base, so there "
                "is no evidence to answer from."))
    elif question_ranking:
        if IMAGE_DEPENDENT.search(question):
            check.update(answerable=False, reason=(
                "This question is about what an image shows. Upload the image, or ask a question "
                "that does not depend on one."))
        elif check["generic_question"]:
            check.update(answerable=False, reason=(
                "This question is asked about hundreds of different images, so it has no single "
                "answer without an image. Upload an image or ask a more specific question."))
        elif question_ranking[0][1] < MIN_QUESTION_SIMILARITY:
            check.update(answerable=False, reason=(
                "The knowledge base does not cover this question: none of its notes asks "
                "anything close enough to it."))
    return check


def retrieve_vectors(client, question_vector=None, image_vector=None, top_k=5,
                     image_weight=IMAGE_WEIGHT, max_image_gap=MAX_IMAGE_GAP, with_check=False,
                     question_text=""):
    question_ranking = (rank_images(client, QUESTION_COLLECTION, question_vector)
                        if question_vector is not None else None)
    image_ranking = (rank_images(client, IMAGE_COLLECTION, image_vector)
                     if image_vector is not None else None)
    rankings = [(source, weight, ranking) for source, weight, ranking in
                (("question", 1.0, question_ranking), ("image", image_weight, image_ranking))
                if ranking is not None]
    if not rankings:
        return ([], {"answerable": False, "reason": "No question or image."}) if with_check else []
    if len(rankings) == 1:
        images = fuse(rankings, top_k)
    else:
        # Rescored fusion: every candidate from either list is scored by both signals, and equal
        # scores share a rank, so a generic question cannot favour arbitrary images. Candidates
        # more than max_image_gap below the best image match are dropped, so the question can
        # re-rank images that look like the query but cannot bring in unrelated ones.
        found_by = {}
        for source, _, ranking in rankings:
            for image_id, _ in ranking:
                found_by.setdefault(image_id, []).append(source)
        candidates = sorted(found_by)
        image_scores = score_images(client, IMAGE_COLLECTION, image_vector, candidates)
        question_scores = score_images(client, QUESTION_COLLECTION, question_vector, candidates)
        best = max(image_scores.values())
        keep = {i for i, score in image_scores.items() if score >= best - max_image_gap}
        images = fuse_rescored({i: image_scores[i] for i in keep},
                               {i: v for i, v in question_scores.items() if i in keep},
                               image_weight, top_k)
        for img in images:
            img["sources"] = found_by[img["image_id"]]
    records = fetch_records(client, [img["image_id"] for img in images], question_vector)
    for rank, img in enumerate(images, start=1):
        img["rank"] = rank
        img["records"] = records.get(img["image_id"], [])
    if with_check:
        return images, check_evidence(question_ranking, image_ranking, question_text)
    return images


def retrieve(client, question: str = "", image=None, top_k: int = 5, with_check=False):
    """Retrieve the top_k most relevant training images with all their Q/A records.

    - text only:  images ranked by their best-matching training question
    - image only: images ranked by PLIP image similarity
    - both:       rescored fusion of the two image rankings
    With with_check=True, also returns check_evidence's verdict: (images, check).
    """
    encoder = get_encoder()
    qvec = encoder.encode_text(question) if question.strip() else None
    ivec = encoder.encode_image(image) if image is not None else None
    return retrieve_vectors(client, qvec, ivec, top_k, with_check=with_check, question_text=question)


def retrieve_rows(client, question: str = "", image=None, top_k: int = 5):
    """First, row-level retrieval, kept only for comparison in src/eval_generation.py.

    Returns the top_k rows (not images) by weighted RRF over row rankings, each wrapped as a
    one-note "image" so that generate_answer can format it.
    """
    encoder = get_encoder()
    rankings = []
    for source, weight, collection, vector in (
            ("question", 1.0, QUESTION_COLLECTION,
             encoder.encode_text(question) if question.strip() else None),
            ("image", 1.5, IMAGE_COLLECTION,  # the first version's weight
             encoder.encode_image(image) if image is not None else None)):
        if vector is None:
            continue
        points = client.query_points(collection_name=collection, query=vector,
                                     limit=max(CANDIDATE_DEPTH, top_k), with_payload=True).points
        rankings.append((source, weight, points))
    fused, payload = {}, {}
    for source, weight, points in rankings:
        for rank, p in enumerate(points, start=1):
            fused[p.id] = fused.get(p.id, 0.0) + weight / (RRF_CONSTANT + rank)
            payload.setdefault(p.id, p.payload)
    ranked = sorted(fused, key=lambda i: fused[i], reverse=True)[:top_k]
    return [{"image_id": payload[i].get("image_id"), "rank": rank, "sources": [],
             "records": [{"record_id": payload[i]["record_id"], "question": payload[i]["question"],
                          "answer": payload[i]["answer"]}]}
            for rank, i in enumerate(ranked, start=1)]


def flat_records(images):
    """Flatten retrieved images to their rows (for metrics and simple consumers)."""
    return [dict(rec, image_id=img["image_id"], image_rank=img["rank"])
            for img in images for rec in img["records"]]
