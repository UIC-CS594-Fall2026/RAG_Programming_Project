"""Evaluate RAG answer generation on the deployed pipeline.

Uses src.retrieval.retrieve (top-k training images with all their Q/A notes) and
src.generation.generate_answer, exactly as the API does, on a fixed random sample of a split.

Two input modes are scored, because the reference answer only makes sense when the question
is given:
  text        question only
  multimodal  question + image (deployed fusion)

Scoring. Gemini answers in sentences, so exact match is reported but is not the main metric.
  judge        a strict LLM judge (GEMINI_MODEL) labels each answer CORRECT, INCORRECT or DECLINED
               against the reference. Hedged lists of several candidates and negations of the
               reference count as INCORRECT. This gives the "correct" and "declined" rates.
  mentions_reference  open-ended only: the normalised reference appears in the answer. Lenient
               upper bound: it also counts negations such as "it does not show X".
  token_f1     token F1 against the reference, low by construction for sentence answers.
  retrieval_hit  at least one Q/A row of the k retrieved images has an answer matching the
               reference (token F1 >= 0.5).

Output: evaluation_results/generation_<split>.csv and generation_<split>_summary.json
"""
import argparse
from collections import Counter
import csv
import json
import os
import re
import time
from pathlib import Path

from datasets import load_dataset

from .evaluate import YESNO, normalize, token_f1
from .generation import call_gemini, gemini_models, generate_answer_with_model
from .retrieval import flat_records, retrieve, retrieve_rows
from .vector_store import get_client

MODES = ("text", "multimodal")
# The judge can run on a different Gemini model than the generator, so that evaluation does not
# use up the generator's free-tier daily quota.
JUDGE_MODEL = os.getenv("JUDGE_MODEL") or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
JUDGE_PROMPT = """You grade answers from a pathology question-answering system.

Question: {question}
Reference answer: {reference}
System response: {response}

Label the response with exactly one word:
CORRECT   - the response commits to an answer with the same meaning as the reference
            (synonyms or a more specific form of the same finding are fine).
INCORRECT - the response commits to a different answer, negates the reference, or lists several
            candidate answers without choosing one.
DECLINED  - the response says the information is not available and gives no answer.

Label:"""


def judge(question, reference, response):
    """Returns (label, model). Falls back to the next model when JUDGE_MODEL's quota is used up."""
    text, model = call_gemini(
        JUDGE_PROMPT.format(question=question, reference=reference, response=response),
        models=list(dict.fromkeys([JUDGE_MODEL] + gemini_models())))
    for label in ("INCORRECT", "CORRECT", "DECLINED"):
        if label in (text or "").upper():
            return label, model
    raise ValueError(f"unparseable judge output: {text!r}")


def leading_yes_no(text):
    """'yes' or 'no' if the response starts with that word, else None."""
    match = re.match(r"[\s*_#>\"']*(yes|no)\b", (text or "").lower())
    return match.group(1) if match else None


def score(question, generated, reference):
    ref, gen = normalize(reference), normalize(generated)
    lead = leading_yes_no(generated)
    if ref in YESNO and lead:
        # A response that opens with Yes or No has committed to that answer: score it directly.
        # The LLM judge tends to call a committed "No, the records do not support X" DECLINED.
        label, judged_by = ("CORRECT" if lead == ref else "INCORRECT"), "rule: leading yes/no"
    else:
        label, judged_by = with_retry(judge, question, reference, generated)
    mentions = "" if ref in YESNO else int(bool(ref) and bool(re.search(rf"\b{re.escape(ref)}\b", gen)))
    return {
        "judged_by": judged_by,
        "judge_label": label,
        "correct": int(label == "CORRECT"),
        "declined": int(label == "DECLINED"),
        "mentions_reference": mentions,
        "exact_match": int(gen == ref),
        "token_f1": token_f1(generated, reference),
    }


def with_retry(fn, *args, attempts=6):
    delay = 5
    for attempt in range(attempts):
        try:
            return fn(*args)
        except Exception:  # rate limits, dropped connections and other transient API errors
            if attempt == attempts - 1:
                raise
            time.sleep(delay)
            delay = min(delay * 2, 60)


def main():
    parser = argparse.ArgumentParser(description="Evaluate PathRAG answer generation.")
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    parser.add_argument("--n", type=int, default=150, help="Number of sampled examples.")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--tag", default="", help="Suffix for the output file names.")
    parser.add_argument("--retrieval", choices=["images", "rows"], default="images",
                        help="images: deployed image-level retrieval; rows: first row-level version")
    args = parser.parse_args()
    name = f"generation_{args.split}{'_' + args.tag if args.tag else ''}"

    dataset = load_dataset("flaviagiammarino/path-vqa", split=args.split)
    dataset = dataset.shuffle(seed=args.seed).select(range(min(args.n, len(dataset))))
    client = get_client()

    out = Path("evaluation_results")
    out.mkdir(exist_ok=True)
    rows = []
    for i, row in enumerate(dataset):
        question, answer = str(row["question"]).strip(), str(row["answer"]).strip()
        qtype = "yesno" if normalize(answer) in YESNO else "open"
        for mode in args.modes:
            image = row["image"] if mode == "multimodal" else None
            if args.retrieval == "images":
                images, check = retrieve(client, question=question, image=image, top_k=args.k,
                                         with_check=True)
            else:
                images, check = retrieve_rows(client, question=question, image=image,
                                              top_k=args.k), {"answerable": True}
            records = flat_records(images)
            hit = int(any(token_f1(r.get("answer", ""), answer) >= 0.5 for r in records))
            rec = {"index": i, "mode": mode, "qtype": qtype, "question": question,
                   "reference_answer": answer, "retrieval_hit": hit,
                   "retrieved_answers": " | ".join(r.get("answer", "") for r in records),
                   "generated_answer": "", "generation_error": "", "generation_latency_s": "",
                   "generator_model": "", "judged_by": "", "judge_label": "", "correct": "", "declined": "", "mentions_reference": "",
                   "exact_match": "", "token_f1": ""}
            start = time.perf_counter()
            if not check["answerable"]:
                # The deployed API refuses here without calling Gemini: scored as declined.
                rec.update(generated_answer=f"No answer: {check['reason']}",
                           generator_model="refused by evidence check", judged_by="refusal",
                           judge_label="DECLINED", correct=0, declined=1,
                           mentions_reference="" if qtype == "yesno" else 0, exact_match=0,
                           token_f1=0.0, generation_latency_s=0.0)
                rows.append(rec)
                continue
            try:
                generated, model = with_retry(generate_answer_with_model, question, images)
                rec.update(generated_answer=generated, generator_model=model,
                           generation_latency_s=time.perf_counter() - start,
                           **score(question, generated, answer))
            except Exception as exc:  # recorded, never scored
                rec["generation_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
            rows.append(rec)
            if "RESOURCE_EXHAUSTED" in rec["generation_error"]:
                break
        if rows and "RESOURCE_EXHAUSTED" in rows[-1]["generation_error"]:
            print(f"  Gemini quota exhausted at example {i}; saving partial results.", flush=True)
            rows.pop()
            break
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{len(dataset)} examples", flush=True)

    def mean(recs, key):
        vals = [r[key] for r in recs if r[key] != ""]
        return sum(vals) / len(vals) if vals else None

    summary = {"config": vars(args),
               "generator_models": dict(Counter(r["generator_model"] for r in rows)),
               "judged_by": dict(Counter(r["judged_by"] for r in rows)), "modes": {}}
    for mode in args.modes:
        recs = [r for r in rows if r["mode"] == mode]
        groups = {"overall": recs,
                  "open": [r for r in recs if r["qtype"] == "open"],
                  "yesno": [r for r in recs if r["qtype"] == "yesno"]}
        summary["modes"][mode] = {}
        for group, g in groups.items():
            scored = [r for r in g if r["generation_error"] == ""]
            hits = [r for r in scored if r["retrieval_hit"]]
            misses = [r for r in scored if not r["retrieval_hit"]]
            summary["modes"][mode][group] = {
                "n": len(g),
                "generation_errors": len(g) - len(scored),
                "correct": mean(scored, "correct"),
                "declined": mean(scored, "declined"),
                "mentions_reference": mean(scored, "mentions_reference"),
                "exact_match": mean(scored, "exact_match"),
                "token_f1": mean(scored, "token_f1"),
                "retrieval_hit_at_k": mean(scored, "retrieval_hit"),
                "correct_when_retrieval_hit": mean(hits, "correct"),
                "correct_when_retrieval_miss": mean(misses, "correct"),
                "generation_latency_s": mean(scored, "generation_latency_s"),
            }

    with open(out / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (out / f"{name}_summary.json").write_text(json.dumps(summary, indent=2),
                                                               encoding="utf-8")
    print(json.dumps(summary["modes"], indent=2))


if __name__ == "__main__":
    main()
