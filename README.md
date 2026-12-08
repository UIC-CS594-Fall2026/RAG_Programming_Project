# CS 594: Vector Databases — Programming Project

**University of Illinois Chicago | Fall 2026**

**Instructor:** A. Asudeh

**Course website:** https://asudeh.github.io/teaching/archive/cs594fall26

**Demo video:** https://drive.google.com/drive/folders/1V1MDzCF_R0ySfbuQgkobMYyJHa0ZFjuQ?usp=sharing

---

## 1. Team members 

This was an individual project.
Sarah Zahir Syeda: responsible for all parts of the project.

---

## 2. Project description

**PathRAG** is a vector database and retrieval-augmented generation (RAG) system for pathology
images. Given a pathology image, a question, or both, it finds the most similar already-described
training images in a Qdrant vector database and asks Gemini to answer only from the notes of those
images. It is an educational and research prototype, not a clinical diagnostic system.

**Problem.** Pathology images carry rich visual information but usually lack descriptive metadata.
Someone looking at an unlabeled slide has no text to search with and no description to learn from.

**Objective.** Find out whether existing image descriptions, combined with vector similarity
search and RAG, can produce useful descriptive information about a new pathology image, and
measure how often they do.

**Main functionality.**

- Index 2,599 PathVQA training images and their 19,654 question/answer notes as PLIP vectors in
  Qdrant.
- Accept an image, a question, or both, and retrieve the most similar distinct training images,
  each with all of its notes.
- Answer the question, or describe the image, with Gemini using only the retrieved notes, and cite
  the images used.
- Refuse when the evidence is too weak, instead of guessing.
- Show every retrieved image with its similarity scores and notes, so the answer can be checked.

![PathRAG answering a question about a held-out liver image](docs/images/app_answer.png)

---

## 3. Datasets and system functionalities

### 3.1 Dataset

PathRAG uses **PathVQA** ([flaviagiammarino/path-vqa](https://huggingface.co/datasets/flaviagiammarino/path-vqa)),
where each row is a pathology image from a textbook or the PEIR library, a question and an answer.
About half of the questions are yes/no; the rest are open-ended, such as "what does this image
show?" → "autoimmune hepatitis".

| Split | Distinct images | Q&A rows | Yes/no answers | Use in PathRAG |
|---|---|---|---|---|
| Train | 2,599 | 19,654 | 49.6% | Indexed in Qdrant as the knowledge base |
| Validation | 832 | 6,259 | 49.9% | Used to choose every setting |
| Test | 858 | 6,719 | 50.0% | Held out, scored once |

Each image appears in about 7.6 rows, one per question. No test image is an exact copy of a
training image, although 22 are second photos of a training specimen; Section 8.2 shows they do not
change the results.

### 3.2 Assumptions

PathVQA has no free-text captions, so the question/answer pairs attached to an image are treated as
its description, and a retrieved image counts as relevant when one of its notes contains the
reference answer, since there are no human relevance labels. Only the train split is indexed, so no
evaluation query can retrieve itself, and the whole system runs on a single machine with Qdrant in
Docker and PLIP on CPU.

### 3.3 System functionalities

The system supports three kinds of query:

| Input | What happens | Output |
|---|---|---|
| Image and question | Image search and question search, fused over images | An answer from the notes of images that look like the query and match the question |
| Image only | Image search | A short description built from the notes of the most similar images |
| Question only | Images whose notes ask nearly the same question | An answer, if the knowledge base covers the question |

When the knowledge base holds nothing similar, such as a photo of a house, a kind of diagram it
does not contain, or a text question it does not cover, PathRAG refuses and says why. The closest
matches are still shown, marked as not used.

![PathRAG refusing to answer about a 3D molecular drawing](docs/images/app_refusal.png)

---

## 4. System architecture

![PathRAG architecture](docs/images/architecture.png)

**Embedding and storage.** Offline, `src/ingest.py` runs every training row through PLIP
(`vinid/plip`, a CLIP ViT-B/32 model fine-tuned on pathology image/text pairs), which maps images
and text into the same 512-dimensional space. Each row's image vector and question vector are
stored in two Qdrant collections, `pathrag_images` and `pathrag_text_question_only`, with cosine
distance. Every point carries its question, answer and an `image_id` shared by all rows of the same
image, which has a payload index so that Qdrant can group and filter by image.

**Retrieval.** At query time, the FastAPI backend (`src/api.py`) embeds the uploaded image and the
question with the same PLIP model. `src/retrieval.py` searches both collections with Qdrant's
grouped search, so each returns the 20 nearest *distinct* images rather than 20 rows of the same
picture. The images from both lists are then rescored on both signals, image similarity and best
question similarity; any image far less similar than the best match (more than 0.15 below it) is
dropped, and the two rankings are merged with Reciprocal Rank Fusion. For the top five images, all
of their question/answer notes are fetched, about 38 in total.

**Evidence check.** Before anything is generated, `check_evidence` decides whether these notes are
good enough to answer from. An image whose best match is below 0.85 similarity does not resemble
anything in the knowledge base, so PathRAG refuses. Without an image, it also refuses questions
that only make sense with one, generic questions such as "what is present?", and questions with no
close match among the training questions.

**Generation.** Otherwise `src/generation.py` passes the notes to Gemini (`gemini-3.5-flash-lite`),
one block per image in rank order. Gemini never sees the query image, only the notes, and is asked
for one short answer that cites the images it used, or a short description when no question is
given. The answer, the evidence and the retrieved images go back to the Streamlit app (`app.py`),
which shows them side by side so every answer can be checked.

The figure shows the five images retrieved for a held-out liver image. The two most similar come
from the same disease, and their notes give the answer:

![Query image and the five retrieved training images](docs/images/retrieval_example.png)

---

## 5. Implementation choices

PathRAG uses **Qdrant** as the vector database, **PLIP** for image and text embeddings, Reciprocal
Rank Fusion to combine image and question search, **Gemini** for generation, **FastAPI** for the
backend and **Streamlit** for the interface. Every setting was chosen on the validation split.

**Retrieve images, not rows.** PathVQA repeats each image once per question, so a plain top-5
search returned five rows of mostly the same image (1.16 distinct images on average), giving Gemini
very little to work with. Grouping by `image_id` in Qdrant returns five different images with all of
their notes. This was the largest single improvement: the answer appeared in the retrieved evidence
for 54% of open-ended test questions instead of 31%.

**Refuse rather than guess.** Nearest-neighbour search always returns something, and Gemini never
sees the query image, so without a check it answers confidently from unrelated notes, for example
"extremities" for a photo of a house. The 0.85 image cutoff was set from validation data: 99% of
real pathology images reach it, while a house photo (0.66), a screenshot (0.79), random noise (0.80)
and a 3D molecular drawing (0.83) do not.

---

## 6. Installation and dependencies

### 6.1 Dependencies

**System:** Python 3.10 or 3.11, Docker Desktop (for Qdrant), about 2 GB of disk for the PLIP
weights and the Qdrant data, and a Google Gemini API key for answer generation (optional: without
it, the API returns the retrieved evidence only). A GPU speeds up indexing but is not required; all
results were produced on CPU.

**Python packages** (`requirements.txt`):

| Package | Used for |
|---|---|
| `torch`, `transformers` | Running the PLIP encoder |
| `qdrant-client` (≥ 1.10) | Talking to Qdrant, including grouped search |
| `datasets`, `Pillow`, `numpy` | Loading PathVQA and handling images |
| `fastapi`, `uvicorn`, `python-multipart` | The API and image uploads |
| `streamlit` (≥ 1.67), `requests` | The app and its calls to the API |
| `google-genai`, `python-dotenv` | Gemini and loading `.env` |
| `tqdm` | Progress bars during indexing |

Qdrant itself runs from the `qdrant/qdrant` Docker image in `docker-compose.yml`.

### 6.2 Project structure

```text
.
├── app.py                  Streamlit app (Ask, Evaluation results, How it works)
├── .streamlit/config.toml  Light theme
├── docker-compose.yml      Local Qdrant server
├── requirements.txt
├── .env.example            Configuration template
├── .gitignore              Keeps .env, data and caches out of git
├── AI_USAGE.md             How AI tools were used in this project
├── demo_inputs/            Held-out test images used as demos
├── docs/images/            Figures and screenshots used in this README
└── src/
    ├── config.py           Settings loaded from .env
    ├── encoder.py          PLIP image and text encoder
    ├── vector_store.py     Qdrant client, collections and search
    ├── ingest.py           Indexes the PathVQA train split
    ├── add_image_ids.py    Adds image_id and its payload index to an existing index
    ├── reindex_text.py     Rebuilds a text collection with another template
    ├── retrieval.py        Grouped search, rescored fusion, image gate, evidence check
    ├── generation.py       Gemini prompt, call and model fallback
    ├── api.py              FastAPI backend
    ├── eval_images.py      Image-level retrieval evaluation (deployed retrieval)
    ├── eval_generation.py  End-to-end answer evaluation with an LLM judge
    ├── experiments.py      Row-level fusion experiments (first version)
    └── evaluate.py         Per-mode retrieval evaluation and latency (first version)
```

### 6.3 Setup

```bash
git clone https://github.com/UIC-CS594-Fall2026/RAG_Programming_Project.git
cd RAG_Programming_Project
python -m venv .venv
source .venv/bin/activate        # macOS/Linux
# .venv\Scripts\activate         # Windows

pip install -r requirements.txt
cp .env.example .env             # then put your Gemini key in .env
```

The first run downloads the PLIP weights from Hugging Face.

### 6.4 Configuration

All settings live in `.env`:

| Variable | Default | Meaning |
|---|---|---|
| `QDRANT_URL` | `http://localhost:6333` | Qdrant server address |
| `IMAGE_COLLECTION` | `pathrag_images` | Image vectors |
| `QUESTION_COLLECTION` | `pathrag_text_question_only` | Question vectors, used for queries |
| `TEXT_COLLECTION` | `pathrag_text` | Question + answer vectors, used in experiments |
| `PLIP_MODEL` | `vinid/plip` | Hugging Face model ID |
| `DEVICE` | `auto` | `auto`, `cpu` or `cuda` |
| `IMAGE_WEIGHT` | `1.0` | Weight of the image ranking in fusion (the question ranking has 1.0) |
| `MAX_IMAGE_GAP` | `0.15` | Fusion drops candidates this far below the best image similarity |
| `MIN_IMAGE_SIMILARITY` | `0.85` | Images whose best match is below this are refused |
| `MIN_QUESTION_SIMILARITY` | `0.97` | Text-only questions below this are refused |
| `GEMINI_API_KEY` | empty | Gemini key. Empty means evidence only. |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Model used for answers |
| `GEMINI_FALLBACK_MODELS` | `gemini-3.5-flash,gemini-3.6-flash,gemini-3.7-flash` | Tried in order when a model's daily quota is used up |
| `JUDGE_MODEL` | same as `GEMINI_MODEL` | Judge model in `src/eval_generation.py` |

Keep `.env` private. It is in `.gitignore` and must never be committed.

### 6.5 Start Qdrant and index the training data

```bash
docker compose up -d                 # Qdrant dashboard: http://localhost:6333/dashboard
python -m src.ingest --limit 100     # quick smoke test
python -m src.ingest                 # full train split, all collections, image_id index
```

Indexing embeds 19,654 rows and takes a while on CPU. An index built before `image_id` existed can
be upgraded in place with `python -m src.add_image_ids`.

---

## 7. Running the system

### 7.1 Start the API and the app

```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000     # terminal 1, API docs at http://localhost:8000/docs
streamlit run app.py                               # terminal 2, app at http://localhost:8501
```

### 7.2 Using the app

In the **Ask** tab:

- **Demo images** are three held-out test images. *Liver* and *Vasculitis* are answered (two
  questions each, plus **Describe the image** with no question); *DNA model*, a 3D molecular
  drawing, is refused. Neither answerable demo is a near-copy of a training image.
- **Upload** takes any image. A non-pathology photo is refused.
- **No image** suggests text questions the knowledge base covers.
- For demo questions a blue box shows the correct answer from the dataset and whether the retrieved
  notes contain it. It is there for checking; PathRAG does not use it.

The API can also be called directly:

```bash
curl -X POST http://localhost:8000/ask \
  -F "question=what does this image show?" \
  -F "image=@demo_inputs/test_liver.jpg" \
  -F "top_k=5"
```

### 7.3 Reproduce the evaluation

```bash
# Image-level retrieval on every validation and test question (deployed retrieval).
# --rescore adds the rescored-fusion variants. Rankings are cached in evaluation_results/.
python -m src.eval_images --split validation --rescore
python -m src.eval_images --split test --rescore

# End-to-end answers on 112 sampled test questions (seed 0), deployed system.
# Needs GEMINI_API_KEY; about two Gemini calls per question.
python -m src.eval_generation --split test --n 112 --modes multimodal --tag final

# Earlier versions, for the comparisons in Section 8.3
python -m src.eval_generation --split test --n 112 --modes multimodal --retrieval rows --tag prompt_v2
python -m src.experiments --split validation      # row-level fusion variants
python -m src.evaluate --split test --limit 0 --k 5   # row-level per-mode retrieval and latency
```

Results are written to `evaluation_results/`, which is in `.gitignore` because the caches are
large. The first-prompt and row-level runs used earlier versions of the prompt and retrieval;
`--retrieval rows` reproduces the row-level retrieval, but re-running any of them uses the current
prompt.

---

## 8. Evaluation methodology and experimental results

### 8.1 Setup and metrics

**Retrieval** is measured on every validation (6,259) and test (6,719) question, querying with the
question, its image, or both. A retrieved image counts as relevant when one of its notes has an
answer matching the reference answer (token F1 ≥ 0.5), so **Hit@5** asks the question that matters
for RAG: does the evidence handed to Gemini contain the answer? Exact-answer match, MRR@5, nDCG@5
and P@5 are reported alongside. Only open-ended questions are reported, because almost every image
has both a "yes" and a "no" note, which puts yes/no Hit@5 close to 1.0 for every variant, random
included.

**Generation** is measured end to end on 112 randomly sampled test questions (57 open-ended, 55
yes/no), with the image and the question. Gemini answers in sentences while the references are a
word or two, so exact match is close to useless. Instead a strict LLM judge
(`gemini-3.5-flash-lite`) labels each answer **correct** (it commits to the reference finding,
synonyms allowed), **incorrect** (it commits to something else, negates it, or lists several
candidates) or **declined**. A yes/no answer that starts with "Yes" or "No" is scored directly. A
hand check of 16 judge labels found no errors.

All settings were chosen on validation, and the test split was scored once, on CPU.

### 8.2 Retrieval results

![Open-ended Hit@5 on the test split](docs/images/retrieval_results.png)

| Test split, open-ended (3,357 questions) | Hit@5 | Exact answer | MRR | nDCG@5 | P@5 |
|---|---|---|---|---|---|
| 5 random images | 0.110 | 0.093 | 0.053 | 0.067 | 0.024 |
| Question only | 0.191 | 0.163 | 0.126 | 0.142 | 0.086 |
| Image only | 0.534 | 0.484 | 0.441 | 0.458 | 0.259 |
| Plain fusion, image weight 1.5 | 0.542 | 0.490 | 0.442 | 0.463 | 0.265 |
| Rescored fusion, no gate | 0.568 | 0.519 | 0.485 | 0.500 | 0.311 |
| **Rescored fusion + image gate (deployed)** | **0.558** | **0.508** | **0.475** | **0.490** | **0.298** |

For 56% of open-ended test questions the notes of the five retrieved images contain the answer, five
times as often as for five random images, and for 51% they contain it word for word. The ranking of
the variants is the same as on validation, so the settings did not overfit. The gains are not noise:
a paired bootstrap (2,000 resamples) puts the deployed fusion +0.024 above image search alone (95%
interval +0.017 to +0.030) and +0.016 above plain fusion (+0.010 to +0.023). Near-copies do not
explain the result either: without the 22 test images that are second photos of a training
specimen, Hit@5 is 0.550. For comparison, the first, row-level version reached 0.312.

### 8.3 Generation results

![Correct, declined and incorrect answers across versions](docs/images/generation_results.png)

| Deployed system, 112 test questions | Correct | Declined | Incorrect |
|---|---|---|---|
| Open-ended (57) | **38.6%** | 10.5% | 50.9% |
| Yes/no (55) | **78.2%** | 0.0% | 21.8% |
| All (112) | **58.0%** | 5.4% | 36.6% |

Answers follow retrieval closely. When the retrieved notes held the answer, Gemini was right on 20
of 30 open-ended questions; when they did not, on 2 of 27. The image is what makes descriptive
answers possible at all: from the question alone, the first version got 0 of 57 open-ended
questions right. Against row-level retrieval with the same prompt, the deployed system gains 10.7
points overall (95% interval +3.6 to +17.9). The image gate costs a few points (62.5% without it),
a difference that is not statistically clear and that buys evidence which always resembles the
query. None of the 112 test images was refused.

<details>
<summary>Every version on the same 112 questions</summary>

| Version | Open-ended | Yes/no | All | Declined |
|---|---|---|---|---|
| Question only, row-level, first prompt | 0.0% | 41.8% | 20.5% | 26.8% |
| Image + question, row-level, first prompt | 28.1% | 30.9% | 29.5% | 42.9% |
| Image + question, row-level, revised prompt | 28.1% | 67.3% | 47.3% | 8.9% |
| Image + question, image-level, no gate | 40.4% | 85.5% | 62.5% | 4.5% |
| **Image + question, deployed** | **38.6%** | **78.2%** | **58.0%** | **5.4%** |

Paired bootstrap on all correct answers: revised prompt +17.9 points (+9.8 to +25.9), image-level
retrieval +15.2 (+8.0 to +23.2), image gate −4.5 (−10.7 to +0.9). Exact match stays at 0–5 of 112
and token F1 below 0.1 in every version, which is why the judge is used. The first run sampled 150
questions; the free Gemini quota ran out at the 113th, so all comparisons use the 112 answered in
every run.

</details>

### 8.4 Latency

| Average per query, CPU, 200 test questions | Embedding | Search | Total |
|---|---|---|---|
| Question only | 30 ms | 38 ms | 68 ms |
| Image only | 96 ms | 38 ms | 134 ms |
| Image + question | 126 ms | 95 ms | 220 ms |

Search covers the grouped queries, the rescoring and fetching the notes (timed around
`retrieve_vectors`). Qdrant is fast at this scale; most of the time goes to PLIP, and Gemini adds one
to several seconds, so generation rather than the vector database dominates response time.

### 8.5 What worked and what did not

Retrieving whole images instead of rows worked best, lifting open-ended Hit@5 from 0.312 to 0.542,
and rescoring the candidates before fusion added a further gain; better evidence turned directly
into better answers (47% to 58% correct on the same questions), and the evidence check refuses
every non-pathology image tried. What did not work was text-only search, since PathVQA questions
refer to specific textbook figures and only 2.5% of test questions can be answered without the
image, and the first prompt, which declined most yes/no questions until it was rewritten to commit
to an answer. For 44% of open-ended questions the retrieved images still do not hold the answer,
and Gemini rarely recovers from that.

---

## 9. Limitations

- **The relevance label is a proxy.** A matching answer does not prove that a retrieved image shows
  the same finding, and many answers are broad categories such as "hepatobiliary".
- **No real captions.** Each note is one question and answer, so descriptions are only as rich as
  the notes of similar images.
- **Gemini never sees the query image.** It cannot check a finding visually and relies entirely on
  the retrieved notes.
- **Candidates come from two top-20 lists.** An image outside both can never be retrieved.
- **The generation evaluation is small and machine-judged.** A rate on 55–57 questions is uncertain
  by about ±12 points, the judge is the same Gemini model, and nothing checks medical correctness
  beyond the PathVQA reference.
- **The refusal cutoffs are global.** 0.8% of real test images fall below the image cutoff and are
  refused.
- **Not for clinical use.** The system has not been validated by pathologists.
- **Engineering.** Indexing embeds one row at a time, and the Qdrant image tag is `latest`.
- **Future work.** Add caption-style data, such as PLIP's caption datasets, to give the knowledge
  base real descriptions, and pass the query image to a vision-language model so it can check
  retrieved findings against the image itself.
