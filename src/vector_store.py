from qdrant_client import QdrantClient, models
from .config import (
    QDRANT_URL, IMAGE_COLLECTION, TEXT_COLLECTION, QUESTION_COLLECTION, VECTOR_SIZE
)

def get_client():
    return QdrantClient(url=QDRANT_URL)

def ensure_collections(client: QdrantClient):
    for name in (IMAGE_COLLECTION, TEXT_COLLECTION, QUESTION_COLLECTION):
        if not client.collection_exists(name):
            client.create_collection(
                collection_name=name,
                vectors_config=models.VectorParams(
                    size=VECTOR_SIZE,
                    distance=models.Distance.COSINE
                )
            )

def upsert_record(client, record_id: int, image_vector: list[float],
                  text_vector: list[float], payload: dict):
    client.upsert(
        collection_name=IMAGE_COLLECTION,
        points=[models.PointStruct(
            id=record_id, vector=image_vector, payload=payload
        )]
    )
    client.upsert(
        collection_name=TEXT_COLLECTION,
        points=[models.PointStruct(
            id=record_id, vector=text_vector, payload=payload
        )]
    )

def search_collection(client, collection: str, vector: list[float], limit: int = 5):
    result = client.query_points(
        collection_name=collection,
        query=vector,
        limit=limit,
        with_payload=True
    )
    return [
        {
            "id": point.id,
            "score": float(point.score),
            **(point.payload or {})
        }
        for point in result.points
    ]
