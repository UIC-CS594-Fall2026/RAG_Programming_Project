"""Index the PathVQA TRAIN split only. Never index validation/test for evaluation."""
import argparse
from datasets import load_dataset
from tqdm import tqdm
from qdrant_client import models
from .encoder import get_encoder
from .vector_store import get_client, ensure_collections
from .config import IMAGE_COLLECTION, TEXT_COLLECTION, QUESTION_COLLECTION
from .add_image_ids import image_hash

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0,
                        help="0 means all training rows; use 100 for a quick smoke test")
    parser.add_argument("--batch-note", action="store_true",
                        help="No-op flag retained for simple CLI compatibility")
    args = parser.parse_args()

    print("Loading PathVQA train split...")
    dataset = load_dataset("flaviagiammarino/path-vqa", split="train")
    if args.limit > 0:
        dataset = dataset.select(range(min(args.limit, len(dataset))))

    encoder = get_encoder()
    client = get_client()
    ensure_collections(client)

    batch_size = 32
    first_row = {}  # image hash -> first record_id with that image; used as image_id
    image_points, text_points, question_points = [], [], []

    def flush():
        if not image_points:
            return
        client.upsert(collection_name=IMAGE_COLLECTION, points=image_points)
        client.upsert(collection_name=TEXT_COLLECTION, points=text_points)
        client.upsert(collection_name=QUESTION_COLLECTION, points=question_points)
        image_points.clear()
        text_points.clear()
        question_points.clear()

    for idx, row in enumerate(tqdm(dataset, desc="Embedding and indexing")):
        try:
            image = row["image"]
            question = str(row["question"]).strip()
            answer = str(row["answer"]).strip()
            if image is None or not question or not answer:
                continue

            # QA text is the available text associated with the image.
            # It is NOT an independently authored image caption.
            text_record = f"Pathology educational question: {question}\nAnswer: {answer}"
            image_vector = encoder.encode_image(image)
            text_vector = encoder.encode_text(text_record)

            payload = {
                "record_id": int(idx),
                "question": question,
                "answer": answer,
                "text": text_record,
                "split": "train",
                # rows of the same image share image_id, so search can group by image
                "image_id": first_row.setdefault(image_hash(image), int(idx)),
            }
            image_points.append(models.PointStruct(
                id=int(idx), vector=image_vector, payload=payload
            ))
            text_points.append(models.PointStruct(
                id=int(idx), vector=text_vector, payload=payload
            ))
            # Question-only vector: used for question-to-question retrieval (best text mode).
            question_points.append(models.PointStruct(
                id=int(idx), vector=encoder.encode_text(question), payload=payload
            ))
            if len(image_points) >= batch_size:
                flush()
        except Exception as exc:
            print(f"Skipping row {idx}: {exc}")

    flush()
    for name in (IMAGE_COLLECTION, TEXT_COLLECTION, QUESTION_COLLECTION):
        client.create_payload_index(name, "image_id", models.PayloadSchemaType.INTEGER, wait=True)

    print(f"Finished indexing {len(dataset)} selected training rows.")
    print("Collections:", IMAGE_COLLECTION, TEXT_COLLECTION, QUESTION_COLLECTION)

if __name__ == "__main__":
    main()
