"""
Evaluation metrics for the claim-level self-healing RAG pipeline:
Accuracy, Precision, Recall, F1-score, and Faithfulness.

Ground truth comes from eval_set.json's "answerable" field.
Prediction: did the pipeline produce an actual answer, or refuse?

  - Ground truth positive = answerable: true
  - Ground truth negative = answerable: false
  - Predicted positive    = pipeline returned an actual answer
  - Predicted negative    = pipeline fully refused
                            ("I don't have enough information...")

Confusion matrix:
  TP = answerable, correctly answered
  TN = unanswerable, correctly refused
  FP = unanswerable, but system answered anyway  <- hallucination risk
  FN = answerable, but system refused unnecessarily

Run:
    python eval_metrics.py
"""

import json
from typing import List
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate

from rag_common import build_llm, build_retriever
import claim_level_self_healing_rag as pipeline

EVAL_SET_FILE = "eval_set_small.json"
REFUSAL_TEXT = "I don't have enough information"


class ClaimSupport(BaseModel):
    claim_fragment: str = Field(description="A short piece of the answer (a phrase or sentence)")
    supported: bool = Field(description="True if directly supported by the context")
    justification: str = Field(description="One short sentence explaining why")


class FaithfulnessScore(BaseModel):
    claim_breakdown: List[ClaimSupport] = Field(
        description="Break the answer into individual factual fragments and judge each one"
    )
    score: float = Field(
        description="A decimal number between 0.0 and 1.0 representing the fraction of "
                    "supported fragments (e.g. 0.75, 1.0, 0.33). Do NOT write it as a "
                    "fraction like '3/3' or '2/3' - always convert to a decimal number."
    )

def score_faithfulness(judge_llm, answer: str, context: str) -> FaithfulnessScore:
    structured = judge_llm.with_structured_output(FaithfulnessScore)
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Break the given answer into individual factual fragments (phrases or sentences). "
         "For EACH fragment, determine if it is directly supported by the context. "
         "Then compute the overall score as: (number of supported fragments) / (total "
         "fragments), and express the FINAL score as a decimal number (e.g. 0.75, 1.0), "
         "never as a fraction like '3/3'. Show your fragment-by-fragment breakdown before "
         "giving the final score."),
        ("human", "Context:\n{context}\n\nAnswer:\n{answer}"),
    ])
    chain = prompt | structured
    return chain.invoke({"context": context, "answer": answer})


def run_pipeline(app, question: str):
    result = app.invoke({
        "question": question, "documents": [], "generation": "",
        "claims": [], "retry_count": 0, "final_answer": "",
    })
    context = "\n\n".join(d.page_content for d in result["documents"])
    return result["final_answer"], context


def main():
    llm = build_llm()
    retriever = build_retriever()
    judge_llm = build_llm()

    pipeline.llm = llm
    pipeline.retriever = retriever
    app = pipeline.build_graph()

    with open(EVAL_SET_FILE) as f:
        eval_set = json.load(f)

    tp = tn = fp = fn = 0
    faithfulness_scores = []
    rows = []

    for item in eval_set:
        question = item["question"]
        ground_truth_answerable = item["answerable"]

        print(f"\n--- {question[:80]} ---")
        answer, context = run_pipeline(app, question)

        predicted_answered = REFUSAL_TEXT not in answer

        if ground_truth_answerable and predicted_answered:
            tp += 1
            outcome = "TP"
        elif (not ground_truth_answerable) and (not predicted_answered):
            tn += 1
            outcome = "TN"
        elif (not ground_truth_answerable) and predicted_answered:
            fp += 1
            outcome = "FP (possible hallucination)"
        else:
            fn += 1
            outcome = "FN (over-refused)"

        print(f"Ground truth answerable: {ground_truth_answerable} | "
              f"System answered: {predicted_answered} | Outcome: {outcome}")

        if predicted_answered:
            f_result = score_faithfulness(judge_llm, answer, context)
            faithfulness_scores.append(f_result.score)
            print(f"Faithfulness: {f_result.score:.3f}")
            print("Breakdown:")
            for frag in f_result.claim_breakdown:
                status = "supported" if frag.supported else "NOT supported"
                print(f"   [{status}] {frag.claim_fragment} - {frag.justification}")

        rows.append({
            "question": question,
            "answerable_ground_truth": ground_truth_answerable,
            "system_answered": predicted_answered,
            "outcome": outcome,
            "final_answer": answer,
        })

    total = tp + tn + fp + fn
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    avg_faithfulness = sum(faithfulness_scores) / len(faithfulness_scores) if faithfulness_scores else 0.0

    print(f"\n{'='*70}")
    print("EVALUATION METRICS SUMMARY")
    print(f"{'='*70}")
    print(f"Confusion matrix: TP={tp}  TN={tn}  FP={fp}  FN={fn}  (total={total})")
    print(f"Accuracy   : {accuracy:.3f}")
    print(f"Precision  : {precision:.3f}")
    print(f"Recall     : {recall:.3f}")
    print(f"F1-score   : {f1:.3f}")
    print(f"Faithfulness (avg over {len(faithfulness_scores)} answered questions): {avg_faithfulness:.3f}")

    with open("eval_metrics_results.json", "w") as f:
        json.dump({
            "confusion_matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "avg_faithfulness": avg_faithfulness,
            "rows": rows,
        }, f, indent=2)
    print("\nFull results saved to eval_metrics_results.json")


if __name__ == "__main__":
    main()