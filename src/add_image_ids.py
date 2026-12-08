"""Add an image_id payload field to every indexed training record.

PathVQA has one row per question, so each training image appears in about 7.6 rows (19,654 rows,
2,599 distinct images). Rows of the same image are grouped by an MD5 hash of the image's RGB pixels.
image_id is the smallest record_id in the group, so it is stable and also a valid record_id.

src/ingest.py writes image_id directly for new indexes; this script upgrades an existing index
without re-embedding. It also creates an integer payload index on image_id, which Qdrant uses for
grouped search and for fetching all rows of an image.
"""
import hashlib

from datasets import load_dataset
from qdrant_client import QdrantClient, models

from .config import IMAGE_COLLECTION, QDRANT_URL, QUESTION_COLLECTION, TEXT_COLLECTION


def image_hash(image):
    return hashlib.md5(image.convert("RGB").tobytes()).hexdigest()


def main():
    print("Hashing PathVQA train images...")
    dataset = load_dataset("flaviagiammarino/path-vqa", split="train")
    first_row, image_of = {}, {}
    for idx, row in enumerate(dataset):
        h = image_hash(row["image"])
        image_of[idx] = first_row.setdefault(h, idx)
    groups = {}
    for idx, image_id in image_of.items():
        groups.setdefault(image_id, []).append(idx)
    print(f"{len(image_of)} rows, {len(groups)} distinct images")

    client = QdrantClient(url=QDRANT_URL, timeout=300)
    for name in (IMAGE_COLLECTION, QUESTION_COLLECTION, TEXT_COLLECTION):
        if not client.collection_exists(name):
            continue
        operations = [
            models.SetPayloadOperation(set_payload=models.SetPayload(
                payload={"image_id": image_id}, points=rows))
            for image_id, rows in groups.items()
        ]
        for start in range(0, len(operations), 100):
            client.batch_update_points(name, operations[start:start + 100], wait=True)
        client.create_payload_index(name, "image_id", models.PayloadSchemaType.INTEGER, wait=True)
        print(f"  {name}: image_id set on {len(image_of)} points, payload index created")


if __name__ == "__main__":
    main()
