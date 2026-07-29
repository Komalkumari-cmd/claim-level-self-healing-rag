"""
Runs your eval_set.json through both pipeline variants and scores faithfulness
using an LLM judge (simple stand-in for Ragas if you don't want the extra setup).

Run:
    python eval.py
"""

import json
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate

from rag_common import build_llm, build_retriever
import self_healing_rag as whole_answer_pipeline
import claim_level_self_healing_rag as claim_level_pipeline


class FaithfulnessScore(BaseModel):
    score: float = Field(description="0.0 to 1.0, how much of the answer is supported by the context")
    justification: str


def score_faithfulness(judge_llm, answer: str, context: str) -> FaithfulnessScore:
    structured = judge_llm.with_structured_output(FaithfulnessScore)
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Score how faithful the answer is to the context, from 0.0 (completely unsupported) "
         "to 1.0 (fully supported). Penalize any claim not present in the context."),
        ("human", "Context:\n{context}\n\nAnswer:\n{answer}"),
    ])
    chain = prompt | structured
    return chain.invoke({"context": context, "answer": answer})


def run_whole_answer(app, retriever, question: str):
    result = app.invoke({
        "question": question, "rewritten_question": "", "documents": [],
        "generation": "", "grounded": False, "retry_count": 0,
    })
    context = "\n\n".join(d.page_content for d in result["documents"])
    return result["generation"], context


def run_claim_level(app, retriever, question: str):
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

    whole_answer_pipeline.llm = llm
    whole_answer_pipeline.retriever = retriever
    claim_level_pipeline.llm = llm
    claim_level_pipeline.retriever = retriever

    app_whole = whole_answer_pipeline.build_graph()
    app_claim = claim_level_pipeline.build_graph()

    with open("eval_set.json") as f:
        eval_set = json.load(f)

    results = []
    for item in eval_set:
        question = item["question"]
        print(f"\n--- {question} ---")

        wa_answer, wa_context = run_whole_answer(app_whole, retriever, question)
        wa_score = score_faithfulness(judge_llm, wa_answer, wa_context)

        cl_answer, cl_context = run_claim_level(app_claim, retriever, question)
        cl_score = score_faithfulness(judge_llm, cl_answer, cl_context)

        print(f"whole-answer faithfulness: {wa_score.score}")
        print(f"claim-level  faithfulness: {cl_score.score}")

        results.append({
            "question": question,
            "answerable": item.get("answerable"),
            "whole_answer": {"answer": wa_answer, "faithfulness": wa_score.score},
            "claim_level": {"answer": cl_answer, "faithfulness": cl_score.score},
        })

    avg_wa = sum(r["whole_answer"]["faithfulness"] for r in results) / len(results)
    avg_cl = sum(r["claim_level"]["faithfulness"] for r in results) / len(results)

    print("\n=== SUMMARY ===")
    print(f"Average whole-answer faithfulness: {avg_wa:.3f}")
    print(f"Average claim-level  faithfulness: {avg_cl:.3f}")

    with open("eval_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nFull results saved to eval_results.json")


if __name__ == "__main__":
    main()