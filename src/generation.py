import os
from google import genai

QA_PROMPT = """You are an educational pathology question-answering assistant.

The records below are the question/answer notes of the PathVQA training images retrieved for the
user's query, ranked from most to least similar image. Within an image, the notes closest to the
user's question come first. They describe similar cases, not necessarily the user's exact image.

Retrieved images and their notes:
{context}

User question:
{question}

How to answer:
- If the question can be answered yes or no, begin with "Yes" or "No" and always choose one.
  Answer "Yes" when the notes, especially those of the top-ranked images, show the finding, organ
  or feature that the question asks about. Answer "No" when they point to a different finding or
  organ, or give no support for it.
- Otherwise begin with a short answer of a few words: the answer best supported by the notes,
  preferring higher-ranked images and answers that repeat across images. Commit to one answer and
  do not list alternatives.
- Then add one sentence saying which images support the answer.
- Say that the information is not available only if none of the notes relate to the question.
- This is for education only. Do not present the answer as a clinical diagnosis.
"""

DESCRIBE_PROMPT = """You are an educational pathology assistant.

No question was given, only a pathology image. The notes below are the question/answer pairs of
the most similar PathVQA training images, ranked from most to least similar image.

Retrieved images and their notes:
{context}

Using only these notes, describe in two or three sentences what the image most likely shows,
preferring higher-ranked images and findings that repeat. Do not invent evidence and do not
present this as a clinical diagnosis.
"""


def build_context(images):
    """One block per retrieved image (see src/retrieval.py), with all of its Q/A notes."""
    blocks = []
    for img in images:
        scores = [f"{name} similarity {img[key]:.2f}"
                  for name, key in (("image", "image_score"), ("question", "question_score"))
                  if key in img]
        header = f"Image [{img['rank']}]" + (f" ({', '.join(scores)})" if scores else "")
        notes = "\n".join(f"- Q: {r['question']} A: {r['answer']}" for r in img["records"])
        blocks.append(f"{header}\n{notes}")
    return "\n\n".join(blocks)


_exhausted_models = set()  # models whose daily quota ran out in this process


def gemini_models():
    """GEMINI_MODEL first, then GEMINI_FALLBACK_MODELS (comma-separated), in order."""
    primary = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    fallbacks = os.getenv("GEMINI_FALLBACK_MODELS",
                          "gemini-3.5-flash,gemini-3.6-flash,gemini-3.7-flash")
    models = [primary] + [m.strip() for m in fallbacks.split(",") if m.strip()]
    return list(dict.fromkeys(models))


def call_gemini(prompt, models=None):
    """Return (text, model). When a model's daily free-tier quota is exhausted, move on to the
    next model. Per-minute rate limits and other errors are raised for the caller to retry."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set.")
    client = genai.Client(api_key=api_key)
    last_error = None
    for model in models or gemini_models():
        if model in _exhausted_models:
            continue
        try:
            response = client.models.generate_content(model=model, contents=prompt)
            return response.text, model
        except Exception as exc:
            message = str(exc)
            if "RESOURCE_EXHAUSTED" in message and "PerMinute" not in message:
                _exhausted_models.add(model)  # daily quota: try the next model
                last_error = exc
                continue
            raise
    raise RuntimeError(f"RESOURCE_EXHAUSTED on every configured Gemini model: {last_error}")


def generate_answer_with_model(question, retrieved_images):
    context = build_context(retrieved_images)
    if question.strip():
        prompt = QA_PROMPT.format(context=context, question=question)
    else:
        prompt = DESCRIBE_PROMPT.format(context=context)
    return call_gemini(prompt)


def generate_answer(question, retrieved_images):
    return generate_answer_with_model(question, retrieved_images)[0]
