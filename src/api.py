import os
from io import BytesIO
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from PIL import Image, UnidentifiedImageError
from .config import GEMINI_MODEL, IMAGE_COLLECTION, QUESTION_COLLECTION
from .vector_store import get_client, ensure_collections
from .retrieval import retrieve
from .generation import generate_answer_with_model

app = FastAPI(
    title="PathRAG API",
    description="Educational multimodal pathology retrieval-augmented QA prototype"
)

@app.on_event("startup")
def startup():
    client = get_client()
    ensure_collections(client)
    for name in (IMAGE_COLLECTION, QUESTION_COLLECTION):
        if client.get_collection(name).points_count == 0:
            raise RuntimeError(
                f"Collection '{name}' is empty. Run `python -m src.ingest` "
                "(or `python -m src.reindex_text --template question_only "
                "--target pathrag_text_question_only` for an existing index)."
            )

@app.get("/health")
def health():
    """Service status for the UI: index sizes and whether generation is configured."""
    status = {
        "status": "ok",
        "project": "PathRAG",
        "generation_configured": bool(os.getenv("GEMINI_API_KEY")),
        "generation_model": GEMINI_MODEL,
    }
    try:
        client = get_client()
        status["collections"] = {
            name: client.get_collection(name).points_count
            for name in (IMAGE_COLLECTION, QUESTION_COLLECTION)
        }
        status["indexed_records"] = status["collections"][IMAGE_COLLECTION]
    except Exception as exc:  # Qdrant unreachable: report instead of failing
        status["status"] = "degraded"
        status["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
    return status

@app.post("/ask")
async def ask(
    question: str = Form(""),
    image: UploadFile | None = File(default=None),
    top_k: int = Form(5)
):
    if not question.strip() and image is None:
        raise HTTPException(400, "Provide a question, an image, or both.")
    if not 1 <= top_k <= 20:
        raise HTTPException(400, "top_k must be between 1 and 20.")

    pil_image = None
    if image is not None:
        try:
            raw = await image.read()
            pil_image = Image.open(BytesIO(raw)).convert("RGB")
        except (UnidentifiedImageError, OSError):
            raise HTTPException(400, "Uploaded file is not a valid image.")

    client = get_client()
    records, check = retrieve(client, question=question, image=pil_image, top_k=top_k,
                              with_check=True)
    model = None
    if not check["answerable"]:
        # Not enough evidence: refuse instead of letting Gemini answer from unrelated notes.
        answer = f"No answer: {check['reason']}"
    else:
        try:
            answer, model = generate_answer_with_model(question, records)
        except Exception as exc:  # keep retrieval usable if generation is unavailable
            answer = f"[generation unavailable: {type(exc).__name__}: {str(exc)[:200]}] Showing retrieved evidence only."
    return {"question": question, "answer": answer, "answered_by": model, "check": check,
            "retrieved": records}
