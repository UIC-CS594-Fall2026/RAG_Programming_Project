"""PathRAG Streamlit interface.

Ask:          query the FastAPI backend with an image, a question, or both, and inspect the evidence.
Evaluation:   the main retrieval and generation results on the held-out PathVQA test split.
How it works: the architecture of the system.
"""
import json
import re
import time
from collections import Counter
from pathlib import Path

import altair as alt
import pandas as pd
import requests
import streamlit as st

from src.config import IMAGE_WEIGHT, RRF_CONSTANT

API_URL = "http://localhost:8000"
DEMO_DIR = Path(__file__).parent / "demo_inputs"
PRIMARY = "#9B2C6E"
MUTED = "#C9CED6"

# Demo images from the PathVQA test split (never indexed). Each question was asked about the same
# image in the test split; the answers are the dataset's reference answers.
DEMOS = [
    # Held-out test images that are not near-copies of a training image (best match below 0.98).
    {"file": "test_liver.jpg", "title": "Liver", "questions": {
        "what does this image show?": "autoimmune hepatitis",
        "does this image show autoimmune hepatitis?": "yes",
    }},
    {"file": "test_vasculitis.jpg", "title": "Vasculitis", "questions": {
        "what does this image show?": "vasculitis",
        "does this image show vasculitis, polyarteritis nodosa?": "yes",
    }},
    # A 3D molecular drawing: nothing like it is in the index, so PathRAG refuses to answer.
    {"file": "test_0.jpg", "title": "DNA model", "out_of_scope": True, "questions": {
        "how are the histone subunits charged?": "positively charged",
    }},
]
DESCRIBE = "Describe the image (no question)"
GENERIC_QUESTIONS = ["what does this image show?", "what is present?", "where is this?"]
# Text-only questions that the knowledge base covers (checked on the test split), with the
# PathVQA reference answers. Generic or image-dependent questions are refused without an image.
TEXT_QUESTIONS = {
    "what are the tubular epithelial cells distended with?": "cytoplasmic vacuoles",
    "what is involved in the pathogenesis of cardiac oedema?": "mechanisms",
    "what are filled with blood clot?": "the open wound",
    "do stress induce involution in baby with hyaline membrane disease?": "yes",
}
OPEN_QUESTION_WORDS = {"what", "where", "how", "which", "who", "when", "why"}

st.set_page_config(page_title="PathRAG", page_icon="🔬", layout="wide",
                   initial_sidebar_state="expanded")
st.html("""<style>
.block-container {padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1380px;}
h1 {letter-spacing: -0.02em;}
h3, h4 {letter-spacing: -0.01em;}
.pr-eyebrow {font-size: .76rem; font-weight: 600; letter-spacing: .07em; text-transform: uppercase;
             color: #9B2C6E; margin: 0 0 -.4rem 0;}
.pr-label {font-size: .72rem; font-weight: 600; letter-spacing: .06em; text-transform: uppercase;
           color: #8A93A2; margin: 0 0 .25rem 0;}
.pr-bar {height: 6px; background: #EEF0F3; border-radius: 99px; overflow: hidden; margin: .1rem 0 .5rem 0;}
.pr-bar > span {display: block; height: 100%; background: #9B2C6E; border-radius: 99px;}
.pr-step {font-size: 1.6rem; font-weight: 700; color: #9B2C6E; line-height: 1;}
.pr-kpi {border: 1px solid #E3E6EB; border-radius: .6rem; padding: .85rem 1rem; background: #FFFFFF;}
.pr-kpi-label {font-size: .82rem; color: #5B6472; margin-bottom: .2rem;}
.pr-kpi-value {font-size: 1.7rem; font-weight: 650; color: #1E2430; line-height: 1.2;}
.pr-kpi-value.accent {color: #9B2C6E;}
.pr-kpi-note {font-size: .8rem; color: #8A93A2; margin-top: .25rem;}
div[data-testid="stMetricValue"] {font-size: 1.55rem;}
</style>""")


# ---------------------------------------------------------------- helpers

def md_escape(text):
    """Escape characters Streamlit markdown would interpret (including $ for LaTeX)."""
    return re.sub(r"([\\`*_{}\[\]<>#+!|$~])", r"\\\1", str(text))


def normalize(text):
    return " ".join(re.sub(r"[^\w\s]", "", str(text).lower()).split())


@st.cache_data(ttl=10, show_spinner=False)
def get_health():
    try:
        response = requests.get(f"{API_URL}/health", timeout=5)
        response.raise_for_status()
        return response.json()
    except requests.RequestException:
        return None


@st.cache_resource(show_spinner="Loading PathVQA training images for previews...")
def load_train_split():
    from datasets import load_dataset
    return load_dataset("flaviagiammarino/path-vqa", split="train")


@st.cache_data(show_spinner=False, max_entries=500)
def train_thumbnail(record_id):
    try:
        image = load_train_split()[int(record_id)]["image"].convert("RGB")
        image.thumbnail((360, 360))
        return image
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def square_thumbnail(path, size=320):
    from PIL import Image, ImageOps
    return ImageOps.fit(Image.open(path).convert("RGB"), (size, size))


def search_mode(has_question, has_image):
    if has_question and has_image:
        return "Image + text"
    if has_image:
        return "Image search"
    if has_question:
        return "Text search"
    return "None"


def pick_demo(file_name):
    if st.session_state.get("demo") != file_name:
        st.session_state.result = None  # the shown result belonged to another image
        st.session_state.question = ""
    st.session_state.demo = file_name


def clear_result():
    st.session_state.result = None


def use_suggestion():
    choice = st.session_state.get("suggestion")
    if choice:
        st.session_state.question = "" if choice == DESCRIBE else choice
    st.session_state.suggestion = None


def reference_for(question, demo_file):
    for demo in DEMOS:
        if demo["file"] == demo_file:
            return demo["questions"].get(question.strip())
    return None


def call_api(question, image_bytes, image_name, top_k):
    files = {"image": (image_name, image_bytes, "image/jpeg")} if image_bytes else None
    start = time.perf_counter()
    response = requests.post(f"{API_URL}/ask", data={"question": question, "top_k": top_k},
                             files=files, timeout=180)
    elapsed = time.perf_counter() - start
    if response.status_code == 400:
        raise ValueError(response.json().get("detail", "Bad request"))
    response.raise_for_status()
    return response.json(), elapsed


# ---------------------------------------------------------------- sidebar

health = get_health()
with st.sidebar:
    st.markdown("## 🔬 PathRAG")
    st.caption("Retrieval-augmented answers for pathology images")

    st.markdown('<p class="pr-label">System status</p>', unsafe_allow_html=True)
    if health is None:
        st.markdown(":red[●] **API offline**")
        st.caption("Start Qdrant, then run `uvicorn src.api:app --port 8000`.")
    else:
        lines = [":green[●] API online" if health.get("status") == "ok"
                 else ":orange[●] API online, Qdrant unreachable"]
        lines.append(f":green[●] Answers by {health.get('generation_model', 'Gemini')}"
                     if health.get("generation_configured")
                     else ":orange[●] Answer generation not configured")
        st.markdown("  \n".join(lines))
    if st.button("Refresh status", width="stretch"):
        get_health.clear()
        st.rerun()

    st.divider()
    st.markdown('<p class="pr-label">Retrieval settings</p>', unsafe_allow_html=True)
    top_k = st.slider("Images to retrieve", 1, 10, 5)
    show_images = st.toggle("Show matching training images", value=True,
                            help="Loads the PathVQA training images locally to preview each "
                                 "retrieved image. The first load takes a few seconds.")
    st.divider()
    st.caption("Educational and research prototype. Not for clinical diagnosis or treatment "
               "decisions.")


# ---------------------------------------------------------------- header

st.markdown('<p class="pr-eyebrow">Vector database + RAG · PathVQA · PLIP · Qdrant</p>',
            unsafe_allow_html=True)
st.title("PathRAG")
st.markdown("Find similar, already-described pathology images and get an answer grounded in "
            "their records.")

ask_tab, eval_tab, how_tab = st.tabs(["Ask", "Evaluation results", "How it works"])


# ---------------------------------------------------------------- ask tab

with ask_tab:
    left, right = st.columns([5, 7], gap="large")

    with left:
        image_bytes = image_name = None
        demo_file = None
        with st.container(border=True):
            st.markdown("##### 1 · Choose an image")
            source = st.segmented_control("Image source", ["Upload", "Demo images", "No image"],
                                          default="Upload", key="source", on_change=clear_result,
                                          label_visibility="collapsed")
            if source == "Upload":
                uploaded = st.file_uploader("Upload a pathology image",
                                            type=["png", "jpg", "jpeg", "tif", "tiff"],
                                            on_change=clear_result,
                                            label_visibility="collapsed")
                if uploaded:
                    image_bytes, image_name = uploaded.getvalue(), uploaded.name
            elif source == "Demo images":
                st.caption("Held-out test-split images. None of them is in the index.")
                cols = st.columns(len(DEMOS))
                for col, demo in zip(cols, DEMOS):
                    with col:
                        selected = st.session_state.get("demo") == demo["file"]
                        st.image(square_thumbnail(str(DEMO_DIR / demo["file"])), width="stretch")
                        st.button("✓ " + demo["title"] if selected else demo["title"],
                                  key=f"pick_{demo['file']}", width="stretch",
                                  type="primary" if selected else "secondary",
                                  on_click=pick_demo, args=(demo["file"],))
                demo_file = st.session_state.get("demo")
                if demo_file:
                    image_bytes, image_name = (DEMO_DIR / demo_file).read_bytes(), demo_file
            if image_bytes and source == "Upload":
                st.image(image_bytes, caption=image_name, width="stretch")

        with st.container(border=True):
            st.markdown("##### 2 · Ask a question")
            st.text_area("Question", key="question", height=90,
                         placeholder=("Ask a specific question, e.g. what are the tubular "
                                      "epithelial cells distended with?" if source == "No image"
                                      else "e.g. what is present?  Leave empty to describe "
                                           "the image."),
                         label_visibility="collapsed")
            demo = next((d for d in DEMOS if d["file"] == demo_file), None)
            if source == "No image":
                suggestions = list(TEXT_QUESTIONS)
            elif demo:
                suggestions = list(demo["questions"]) + ([] if demo.get("out_of_scope")
                                                         else [DESCRIBE])
            else:
                suggestions = GENERIC_QUESTIONS
            st.pills("Suggestions", suggestions, key="suggestion", on_change=use_suggestion,
                     label_visibility="collapsed")

        question = st.session_state.get("question", "").strip()
        mode = search_mode(bool(question), image_bytes is not None)
        ready = mode != "None" and health is not None
        st.caption(f"Search mode: **{mode}**" if mode != "None"
                   else "Add an image, a question, or both.")
        run = st.button("Search and answer", type="primary", width="stretch", disabled=not ready)

    if run:
        with right:
            with st.spinner("Embedding the query, searching Qdrant and generating an answer..."):
                try:
                    data, elapsed = call_api(question, image_bytes, image_name, top_k)
                    st.session_state.result = {
                        "data": data, "elapsed": elapsed, "mode": mode,
                        "image": image_bytes, "image_name": image_name, "question": question,
                        "reference": (reference_for(question, demo_file) if demo_file
                                      else TEXT_QUESTIONS.get(question.strip())
                                      if image_bytes is None else None),
                    }
                except ValueError as exc:
                    st.session_state.result = None
                    st.error(str(exc))
                except requests.RequestException as exc:
                    st.session_state.result = None
                    st.error(f"Could not reach the PathRAG API: {exc}")

    with right:
        result = st.session_state.get("result")
        if not result:
            with st.container(border=True):
                st.markdown("##### How to use")
                st.markdown(
                    "1. **Pick an image.** Upload your own or choose a demo image from the test split.\n"
                    "2. **Ask a question,** or leave it empty to get a description of the image.\n"
                    "3. **Search.** PathRAG finds the most similar training images in Qdrant, by "
                    "image and by question, fuses the two rankings, and asks Gemini to answer "
                    "from those images' notes only.")
                st.caption("Image + text gives the best results on descriptive questions. "
                           "See the Evaluation results tab.")
        else:
            data, images = result["data"], result["data"].get("retrieved", [])
            n_notes = sum(len(img.get("records", [])) for img in images)
            descriptive = (not result["question"]
                           or (result["question"].split() or [""])[0].lower() in OPEN_QUESTION_WORDS)
            # Most common answer across images, counted once per image. Yes/no answers say
            # nothing about a descriptive question, so they are ignored there.
            per_image = Counter()
            for img in images:
                answers = {normalize(r.get("answer", "")) for r in img.get("records", [])}
                per_image.update(a for a in answers if a and not (descriptive and a in ("yes", "no")))
            top_answer, top_count = per_image.most_common(1)[0] if per_image else ("", 0)
            # A demo reference can hold several accepted answers separated by " / ".
            references = {normalize(part) for part in (result.get("reference") or "").split(" / ")
                          if part.strip()}
            found_in = [img["rank"] for img in images if references &
                        {normalize(r.get("answer", "")) for r in img.get("records", [])}]

            m1, m2, m3 = st.columns(3)
            m1.metric("Images retrieved", len(images), border=True)
            m2.metric("Notes passed to Gemini", n_notes, border=True)
            m3.metric("Response time", f"{result['elapsed']:.1f} s", border=True)

            with st.container(border=True):
                q_col, a_col = st.columns([1, 3]) if result["image"] else (None, st.container())
                if q_col is not None:
                    q_col.image(result["image"], caption="Query image", width="stretch")
                with a_col:
                    badge = {"Image + text": ":violet-badge[Image + text fusion]",
                             "Image search": ":violet-badge[Image search]",
                             "Text search": ":blue-badge[Text search]"}[result["mode"]]
                    st.markdown(badge)
                    if result["question"]:
                        st.markdown('<p class="pr-label">Question</p>', unsafe_allow_html=True)
                        st.markdown(md_escape(result["question"]))
                    st.markdown('<p class="pr-label">Answer</p>', unsafe_allow_html=True)
                    answer = data.get("answer", "")
                    check = data.get("check") or {"answerable": True}
                    if not check.get("answerable", True):
                        st.error("**No answer given.** " + md_escape(check.get("reason", "")))
                        st.caption("PathRAG only answers when the knowledge base holds similar "
                                   "evidence, instead of guessing from unrelated notes.")
                    elif answer.startswith("[generation unavailable"):
                        st.warning("Answer generation is unavailable right now, so only the "
                                   "retrieved evidence is shown. Check the Gemini key or quota.")
                        with st.expander("Error details"):
                            st.code(answer)
                    else:
                        st.markdown(md_escape(answer))
                        if data.get("answered_by"):
                            st.caption(f"Answered by {data['answered_by']}")
                    if result.get("reference"):
                        where = (f"Found in the notes of image {', '.join(f'#{r}' for r in found_in)}."
                                 if found_in else "Not found in the retrieved notes.")
                        st.info(f"**Correct answer from the dataset** (for checking, not used by "
                                f"PathRAG): **{md_escape(result['reference'])}**. {where}")
                    if top_answer and check.get("answerable", True):
                        st.caption(f"Most common answer across the retrieved images: "
                                   f"**{md_escape(top_answer)}** (in {top_count} of {len(images)})")

            head, dl = st.columns([3, 1], vertical_alignment="bottom")
            head.markdown("#### Retrieved images and their notes"
                          if check.get("answerable", True)
                          else "#### Closest matches (not used for an answer)")
            dl.download_button("Download JSON", json.dumps(data, indent=2),
                               file_name="pathrag_result.json", mime="application/json",
                               width="stretch")

            max_rrf = (1 + IMAGE_WEIGHT) / (RRF_CONSTANT + 1)
            for img in images:
                records = img.get("records", [])
                with st.container(border=True):
                    if show_images:
                        img_col, txt_col = st.columns([1, 3], gap="medium")
                        thumb = train_thumbnail(img.get("image_id"))
                        if thumb is not None:
                            img_col.image(thumb, width="stretch")
                        else:
                            img_col.caption("No preview")
                    else:
                        txt_col = st.container()
                    with txt_col:
                        sources = img.get("sources", [])
                        badges = " ".join(
                            [":violet-badge[Image match]"] * ("image" in sources)
                            + [":blue-badge[Question match]"] * ("question" in sources))
                        scores = [f"{name} {img[key]:.3f}" for name, key in
                                  (("image similarity", "image_score"),
                                   ("question similarity", "question_score")) if key in img]
                        fill = (img["rrf_score"] / max_rrf if len(sources) > 1
                                else img.get("image_score", img.get("question_score", 0.0)))
                        st.markdown(f"**#{img['rank']}** &nbsp; {badges} &nbsp; "
                                    f":gray[{' · '.join(scores)}]")
                        st.html(f'<div class="pr-bar"><span style="width:'
                                f'{max(0.0, min(fill, 1.0)) * 100:.1f}%"></span></div>')

                        def note(r):
                            mark = "✓ " if normalize(r.get("answer", "")) in references else ""
                            return (f"- {mark}**Q:** {md_escape(r.get('question', ''))} "
                                    f"**A:** {md_escape(r.get('answer', ''))}")
                        st.markdown("\n".join(note(r) for r in records[:4]))
                        if len(records) > 4:
                            with st.expander(f"All {len(records)} notes for this image"):
                                st.markdown("\n".join(note(r) for r in records[4:]))
                        st.caption(f"Training image {img.get('image_id')} · {len(records)} notes, "
                                   f"closest to your question first")


# ---------------------------------------------------------------- evaluation tab

RETRIEVAL = pd.DataFrame([
    # variant, open-ended test Hit@5 / exact answer / MRR at the image level, Hit@5 at the row level
    ("Random", 0.110, 0.093, 0.053, 0.030),
    ("Question + answer text", None, None, None, 0.023),
    ("Question only", 0.191, 0.163, 0.126, 0.117),
    ("Image only", 0.534, 0.484, 0.441, 0.298),
    ("Plain fusion, equal weights", 0.519, 0.466, 0.292, 0.239),
    ("Plain fusion, image ×1.5", 0.542, 0.490, 0.442, 0.312),
    ("Rescored fusion, no gate", 0.568, 0.519, 0.485, None),
    ("Rescored + image gate (deployed)", 0.558, 0.508, 0.475, None),
], columns=["Variant", "Image-level Hit@5", "Image-level exact answer", "Image-level MRR",
            "Row-level Hit@5"])

# Same 112 test questions. Rows without "text only" use the image and the question.
GENERATION = pd.DataFrame([
    ("text only, row-level, first prompt", "Open-ended", 0, 10, 47),
    ("row-level, first prompt", "Open-ended", 16, 13, 28),
    ("row-level, revised prompt", "Open-ended", 16, 9, 32),
    ("image-level, no gate", "Open-ended", 23, 5, 29),
    ("deployed: image-level + gate", "Open-ended", 22, 6, 29),
    ("text only, row-level, first prompt", "Yes/no", 23, 20, 12),
    ("row-level, first prompt", "Yes/no", 17, 35, 3),
    ("row-level, revised prompt", "Yes/no", 37, 1, 17),
    ("image-level, no gate", "Yes/no", 47, 0, 8),
    ("deployed: image-level + gate", "Yes/no", 43, 0, 12),
], columns=["Mode", "Question type", "Correct", "Declined", "Incorrect"])


def hit_chart(column, title, x_max):
    data = RETRIEVAL[["Variant", column]].dropna()
    data = data.assign(Kind=data["Variant"].map(
        lambda v: "deployed" if "deployed" in v else "random" if v.startswith("Random") else "other"))
    bars = alt.Chart(data, title=title).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X(f"{column}:Q", scale=alt.Scale(domain=[0, x_max]),
                axis=alt.Axis(format=".0%", title=None, grid=True, tickCount=5)),
        y=alt.Y("Variant:N", sort=None, title=None),
        color=alt.Color("Kind:N", legend=None, scale=alt.Scale(
            domain=["deployed", "other", "random"], range=[PRIMARY, MUTED, "#E8D5C9"])),
        tooltip=["Variant", alt.Tooltip(f"{column}:Q", format=".3f")],
    )
    labels = bars.mark_text(align="left", dx=4, fontSize=11).encode(
        text=alt.Text(f"{column}:Q", format=".3f"), color=alt.value("#1E2430"))
    return alt.layer(bars, labels).properties(height=alt.Step(34)).configure_view(
        stroke=None).configure_axis(labelFontSize=12, labelColor="#3B4352", gridColor="#EEF0F3",
                                    domain=False, labelLimit=230
    ).configure_title(fontSize=14, anchor="start", color="#1E2430", fontWeight=600)


with eval_tab:
    st.caption("Held-out PathVQA test split, 3,357 open-ended questions, k = 5. A retrieved image "
               "counts as relevant when one of its notes has the reference answer (token F1 ≥ 0.5).")
    kpis = [
        ("Open-ended Hit@5, deployed", "0.558", "was 0.312 with one row per result", True),
        ("Answers correct, image + text", "58%", "78% yes/no, 39% open-ended", True),
        ("Query latency, image + text", "220 ms", "before generation, on CPU", False),
        ("Training images indexed", "2,599", "19,654 Q/A notes in Qdrant", False),
    ]
    for col, (label, value, note, accent) in zip(st.columns(4), kpis):
        col.html(f'<div class="pr-kpi"><div class="pr-kpi-label">{label}</div>'
                 f'<div class="pr-kpi-value{" accent" if accent else ""}">{value}</div>'
                 f'<div class="pr-kpi-note">{note}</div></div>')

    c1, c2 = st.columns(2, gap="large")
    with c1:
        with st.container(border=True):
            st.altair_chart(hit_chart("Image-level Hit@5",
                                      "Deployed: 5 distinct images with all their notes", 0.6),
                            width="stretch")
            st.caption("Image search carries most of the signal. Rescored fusion, where every "
                       "candidate image is scored on both image and question similarity, adds "
                       "+0.024 over image search alone (95% bootstrap range +0.017 to +0.030). "
                       "The deployed version also drops images that look too different from the "
                       "query (the image gate), which costs 1 point against the ungated 0.568.")
    with c2:
        with st.container(border=True):
            st.altair_chart(hit_chart("Row-level Hit@5",
                                      "First version: 5 rows, mostly of one image", 0.6),
                            width="stretch")
            st.caption("Each image appears in about 7.6 rows, so the top 5 rows were usually one "
                       "image. Yes/no Hit@5 is not shown: almost every image has both a yes and a "
                       "no note, so it is close to 1.0 for every variant.")

    with st.container(border=True):
        st.markdown("##### Answer generation, 112 test questions judged by an LLM")
        st.caption("Each bar is one version of the system on the same questions, from the first "
                   "version (top) to the deployed one. All but the text-only bar use the image "
                   "and the question.")
        long = GENERATION.melt(["Mode", "Question type"], var_name="Outcome", value_name="Count")
        long["Share"] = long["Count"] / long.groupby(["Mode", "Question type"])["Count"].transform("sum")
        long["Row"] = long["Question type"] + ": " + long["Mode"]
        order = [f"{q}: {m}" for q in ("Open-ended", "Yes/no")
                 for m in GENERATION["Mode"].unique()]
        stacked = alt.Chart(long).mark_bar(cornerRadius=2).encode(
            x=alt.X("Count:Q", stack="normalize", axis=alt.Axis(format=".0%", title=None)),
            y=alt.Y("Row:N", sort=order, title=None),
            color=alt.Color("Outcome:N", sort=["Correct", "Declined", "Incorrect"],
                            scale=alt.Scale(domain=["Correct", "Declined", "Incorrect"],
                                            range=["#3B8C6E", "#E0B458", "#D9DDE3"]),
                            legend=alt.Legend(orient="top", title=None)),
            order=alt.Order("rank:Q"),
            tooltip=["Row", "Outcome", "Count", alt.Tooltip("Share:Q", format=".0%")],
        ).transform_calculate(
            rank="datum.Outcome == 'Correct' ? 0 : datum.Outcome == 'Declined' ? 1 : 2"
        ).properties(height=alt.Step(40)).configure_view(stroke=None).configure_axis(
            labelFontSize=12, labelColor="#3B4352", gridColor="#EEF0F3", domain=False,
            labelLimit=320)
        st.altair_chart(stacked, width="stretch")
        st.caption("The deployed system answers 22 of 57 open-ended and 43 of 55 yes/no questions "
                   "correctly. Making Gemini commit raised yes/no from 31% to 67%, and image-level "
                   "retrieval, with about 38 notes instead of 5, raised it further. The image gate, "
                   "which keeps unrelated images out, costs a few points (63% to 58% overall, not "
                   "statistically clear).")

    with st.expander("Full retrieval table"):
        st.dataframe(RETRIEVAL, hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.3f")
                                    for c in RETRIEVAL.columns[1:]})
    with st.expander("What these numbers do and do not show"):
        st.markdown(
            "- **Near-copies barely matter.** 22 of 858 test images have a near-copy in the "
            "index (cosine similarity at least 0.98). Leaving them out moves open-ended Hit@5 "
            "from 0.558 to 0.550.\n"
            "- **The fusion gain is real.** On 3,357 open-ended questions, the deployed fusion "
            "beats image-only search by 0.024 Hit@5 (95% bootstrap range 0.017 to 0.030) and plain "
            "fusion by 0.016 (0.010 to 0.023).\n"
            "- **It refuses instead of guessing.** Images whose best match is below 0.85 "
            "similarity (0.8% of real test images, but every non-pathology photo tried) and "
            "text-only questions without a close training match are not answered.\n"
            "- **The comparison with other systems depends on the unit.** Hit@5 over images counts "
            "the notes of 5 images, about 38 answers; over rows it counted 5 answers.\n"
            "- **Relevance is a proxy.** A matching answer does not prove the images show the same "
            "finding, and many answers are broad organ systems such as *oral*.\n"
            "- **Generation numbers are rough.** Each rate covers 55 to 57 questions, so it is "
            "uncertain by about 12 points. The judge is the same Gemini model, checked by hand on "
            "16 labels. Always answering yes would score 58% on these yes/no questions. The gain "
            "of the deployed system over row-level retrieval is significant: +11 points overall, 95% range +4 to +18.")


# ---------------------------------------------------------------- how it works tab

with how_tab:
    s1, s2, s3, s4 = st.columns(4)
    steps = [
        ("1", "Embed", "PLIP, a CLIP model trained on pathology images and captions, turns the "
                       "image and the question into 512-dimensional vectors."),
        ("2", "Search", "Qdrant grouped search returns the 20 nearest distinct training images, "
                        "by image similarity and by best-matching training question."),
        ("3", "Fuse", "Qdrant scores every candidate image on both image and question "
                      "similarity, drops images that look too different from the query, and "
                      "Reciprocal Rank Fusion keeps the top k images with all their notes."),
        ("4", "Check & answer", "If the image looks like nothing in the index, or a text "
                                "question is not covered, PathRAG refuses. Otherwise Gemini "
                                "answers from the retrieved notes only and cites the images."),
    ]
    for col, (num, title, text) in zip((s1, s2, s3, s4), steps):
        with col.container(border=True):
            st.markdown(f'<p class="pr-step">{num}</p>', unsafe_allow_html=True)
            st.markdown(f"**{title}**")
            st.caption(text)

    with st.container(border=True):
        st.markdown("##### Architecture")
        st.graphviz_chart("""
digraph {
  rankdir=LR; bgcolor="transparent"; nodesep=0.35; ranksep=0.55;
  node [shape=box style="rounded,filled" fillcolor="#F5F6F8" color="#D5D9E0"
        fontname="Helvetica" fontsize=11 fontcolor="#1E2430" margin="0.18,0.1"];
  edge [color="#9AA3AF" arrowsize=0.7 fontname="Helvetica" fontsize=9 fontcolor="#5B6472"];
  ui   [label="Streamlit UI"];
  api  [label="FastAPI\\n/ask"];
  plip [label="PLIP encoder\\n512-d vectors"];
  img  [label="Qdrant\\nimage index" shape=cylinder fillcolor="#F7E9F1" color="#9B2C6E"];
  q    [label="Qdrant\\nquestion index" shape=cylinder fillcolor="#F7E9F1" color="#9B2C6E"];
  rrf  [label="Rescored RRF\\nover images\\n+ image gate"];
  notes [label="All Q/A notes\\nof top-k images"];
  chk  [label="Evidence\\ncheck" shape=diamond fillcolor="#FFF4E0" color="#E0B458"];
  llm  [label="Gemini\\ngrounded answer"];
  ui -> api -> plip;
  plip -> img [label="image"];
  plip -> q [label="question"];
  img -> rrf [label="images"]; q -> rrf [label="images"]; rrf -> notes -> chk;
  chk -> llm [label="enough evidence"];
  chk -> ui [label="refuse" style=dashed color="#C0392B" fontcolor="#C0392B"];
  llm -> ui [label="answer + evidence" style=dashed];
}""", width="stretch")

    with st.container(border=True):
        st.markdown("##### Components")
        st.dataframe(pd.DataFrame([
            ("Dataset", "PathVQA: 2,599 train images with 19,654 Q/A notes indexed; "
                        "validation and test held out"),
            ("Embeddings", "PLIP (vinid/plip), one shared image and text space"),
            ("Vector database", "Qdrant, cosine distance; rows share record_id and image_id"),
            ("Retrieval unit", "A training image with all its Q/A notes (2,599 images)"),
            ("Retrieval", f"Grouped search by image_id, candidates rescored, RRF ({RRF_CONSTANT})"),
            ("Evidence check", "Refuse if the best image match is below 0.85, or if a text-only "
                               "question is image-dependent, generic, or below 0.97 similarity"),
            ("Generation", "Google Gemini, prompted to answer only from the retrieved notes"),
            ("Serving", "FastAPI backend, Streamlit frontend"),
        ], columns=["Part", "Choice"]), hide_index=True, width="stretch")
