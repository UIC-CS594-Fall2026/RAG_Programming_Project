# AI Usage

**Sarah Zahir Syeda**, CS 594: Vector Databases, Fall 2026

## Tools

- **Claude**: used for code debugging, understanding concepts.

## What Claude helped with

- **Concepts:** how PLIP/CLIP embeddings work, cosine similarity, Reciprocal Rank Fusion and the
  retrieval metrics (Hit@k, MRR, nDCG).
- **Libraries and versions:** finding compatible versions, e.g. the minimum `streamlit` and
  `qdrant-client` versions in `requirements.txt`.
- **Debugging**:
  - Gemini's free daily quota ran out in the middle of an evaluation run; Claude traced the 429
    errors and added a fallback to other Gemini models (`src/generation.py`,
    `src/eval_generation.py`).
  - Adding `image_id` to the existing Qdrant index timed out; Claude found the batches were too
    large and split them (`src/add_image_ids.py`).
  - In the app, switching demo images kept showing the previous answer, and the reference-answer
    box missed answers with two accepted forms; Claude fixed both (`app.py`).
- **Streamlit app:** helped build the interface (`app.py`, `.streamlit/config.toml`).
- **Evaluation:** helped write the evaluation scripts and run the evaluations
  (`src/eval_images.py`, `src/eval_generation.py`).
- **README:** helped edit `README.md` and made the figures in `docs/images/`.

I ran the app and the evaluations myself, checked the results, and tested the system by hand on the
demo images, uploaded images and off-topic images.
