"""Experiment: rebuild the TEXT collection with a different record template.

Reads question/answer payloads from the existing text collection and re-embeds them into a
new collection (same ids/payloads), so image vectors don't need to be recomputed.
Evaluate afterwards with:  TEXT_COLLECTION=<new name> python -m src.evaluate ...
"""
import argparse

from qdrant_client import QdrantClient, models
from tqdm import tqdm

from .config import QDRANT_URL, TEXT_COLLECTION, VECTOR_SIZE
from .encoder import get_encoder

TEMPLATES = {
    "plain": "{question} {answer}",   # no boilerplate prefix
    "question_only": "{question}",
    "answer_only": "{answer}",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--template", choices=TEMPLATES, default="plain")
    parser.add_argument("--target", default="pathrag_text_plain")
    args = parser.parse_args()

    client, encoder = QdrantClient(url=QDRANT_URL, timeout=120), get_encoder()
    if client.collection_exists(args.target):
        client.delete_collection(args.target)
    client.create_collection(
        args.target,
        vectors_config=models.VectorParams(size=VECTOR_SIZE, distance=models.Distance.COSINE),
    )

    total = client.get_collection(TEXT_COLLECTION).points_count
    bar = tqdm(total=total, desc=f"re-embedding ({args.template})")
    offset = None
    while True:
        points, offset = client.scroll(TEXT_COLLECTION, limit=256, offset=offset,
                                       with_payload=True, with_vectors=False)
        batch = []
        for p in points:
            text = TEMPLATES[args.template].format(**p.payload)
            batch.append(models.PointStruct(id=p.id, vector=encoder.encode_text(text),
                                            payload=p.payload))
        if batch:
            client.upsert(args.target, points=batch)
            bar.update(len(batch))
        if offset is None:
            break
    bar.close()
    print(f"Done. {client.get_collection(args.target).points_count} points in {args.target}")


if __name__ == "__main__":
    main()
