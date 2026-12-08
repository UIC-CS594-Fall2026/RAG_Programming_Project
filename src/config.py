import os
from dotenv import load_dotenv

load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
IMAGE_COLLECTION = os.getenv("IMAGE_COLLECTION", "pathrag_images")
TEXT_COLLECTION = os.getenv("TEXT_COLLECTION", "pathrag_text")
PLIP_MODEL = os.getenv("PLIP_MODEL", "vinid/plip")
DEVICE = os.getenv("DEVICE", "auto")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
QUESTION_COLLECTION = os.getenv("QUESTION_COLLECTION", "pathrag_text_question_only")

# Retrieval settings chosen on the validation split (see src/experiments.py).
IMAGE_WEIGHT = float(os.getenv("IMAGE_WEIGHT", "1.0"))
RRF_CONSTANT = 60
CANDIDATE_DEPTH = 20

# Evidence checks, chosen on the validation split (see README 5.3).
# An image whose best match in the index is below this similarity is treated as unrelated to the
# knowledge base: no answer is generated. 99% of validation images are above it.
MIN_IMAGE_SIMILARITY = float(os.getenv("MIN_IMAGE_SIMILARITY", "0.85"))
# A text-only question is answered only if a training question is at least this similar. On
# validation, specific questions above it find the answer 69% of the time, below it 12%.
MIN_QUESTION_SIMILARITY = float(os.getenv("MIN_QUESTION_SIMILARITY", "0.97"))
# In fusion, a candidate image must be within this much image similarity of the best match, so a
# question cannot pull in images that look nothing like the query.
MAX_IMAGE_GAP = float(os.getenv("MAX_IMAGE_GAP", "0.15"))

VECTOR_SIZE = 512  # PLIP's CLIP ViT-B/32 projection dimension
