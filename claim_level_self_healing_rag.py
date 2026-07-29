"""
Self-Healing RAG Pipeline — Claim-Level Grounding + Partial Healing
=====================================================================

retrieve -> generate -> split_claims --+--> grade_claims --+--> finalize_accept (all grounded)
                              |                  ^          |
                              |                  |          +--> heal_claims --> grade_claims (loop)
                              |                  |          |
                              |                  |          +--> finalize_partial (retries exhausted)
                              |
                              +--> finalize_no_claims (pure refusal, zero claims - skip grading entirely)

Fixes applied:
  1. Empty claims list (pure refusal) skips grading entirely instead of
     letting the critic fabricate claims from irrelevant context.
  2. Claims are tagged is_meta=True when they merely state that information
     is absent, rather than asserting a positive fact. finalize_accept and
     finalize_partial now correctly collapse to REFUSAL_MESSAGE when every
     surviving claim is meta-only, so a multi-claim "refusal" answer is
     classified as a refusal, not a false positive.

Run:
    python ingest.py                        # once, to build the vector store
    python claim_level_self_healing_rag.py
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"

import json
from typing import List, TypedDict, Literal

from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from langgraph.graph import StateGraph, END

from rag_common import build_llm, build_retriever

MAX_RETRIES = 2
REFUSAL_MESSAGE = "I don't have enough information in the available documents to answer that."


def banner(title: str):
    print(f"\n{'='*70}\nSTEP: {title}\n{'='*70}")


class ClaimGrade(TypedDict):
    claim: str
    grounded: bool
    is_meta: bool
    reason: str


class GraphState(TypedDict):
    question: str
    documents: List[Document]
    generation: str
    claims: List[ClaimGrade]
    retry_count: int
    final_answer: str


llm = None
retriever = None


class ClaimList(BaseModel):
    claims: List[str] = Field(description="List of atomic, independently-verifiable factual claims")


class ClaimGradeItem(BaseModel):
    claim: str = Field(description="The exact claim text, unchanged")
    grounded: bool
    is_meta: bool = Field(
        description="True if this claim merely states that information is absent or "
                    "not mentioned in the context, rather than asserting a positive fact"
    )
    reason: str = Field(description="One short sentence explaining the verdict")


class ClaimGradeBatch(BaseModel):
    grades: List[ClaimGradeItem]


def retrieve(state: GraphState) -> GraphState:
    banner("1. RETRIEVE")
    print(f"Question: {state['question']}")
    docs = retriever.invoke(state["question"])
    print(f"-> Retrieved {len(docs)} chunks from the vector store:")
    for i, d in enumerate(docs, 1):
        print(f"   [{i}] {d.page_content[:100]}...")
    return {**state, "documents": docs}


def generate(state: GraphState) -> GraphState:
    banner("2. GENERATE")
    context = "\n\n".join(d.page_content for d in state["documents"])
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Answer the question using ONLY the context below. Be factual and concise. "
         "Do not use outside knowledge, even if it is common or widely known information. "
         "If the context does not contain the answer, simply state that the information "
         "is not available in the provided context - do not supplement it with your own "
         "general knowledge.\n\nContext:\n{context}"),
        ("human", "{question}"),
    ])
    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({"context": context, "question": state["question"]})
    print(f"Generated answer:\n{answer}")
    return {**state, "generation": answer}


def split_claims(state: GraphState) -> GraphState:
    banner("3. SPLIT INTO CLAIMS")
    structured_llm = llm.with_structured_output(ClaimList)
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Break the following answer into a list of atomic factual claims. "
         "Each claim should be a single, independently verifiable statement. "
         "Do not add or remove information — only split it. "
         "If the answer is a pure refusal (e.g. states that no relevant information is "
         "available), return an EMPTY list - do not invent claims from anywhere else."),
        ("human", "{answer}"),
    ])
    chain = prompt | structured_llm
    result: ClaimList = chain.invoke({"answer": state["generation"]})
    claims: List[ClaimGrade] = [
        {"claim": c, "grounded": False, "is_meta": False, "reason": ""} for c in result.claims
    ]
    print(f"Split answer into {len(claims)} atomic claims:")
    for i, c in enumerate(claims, 1):
        print(f"   {i}. {c['claim']}")
    return {**state, "claims": claims}


def route_after_split(state: GraphState) -> Literal["grade", "no_claims"]:
    if not state["claims"]:
        print("\n>> No claims extracted (pure refusal) -> skip grading, return refusal directly")
        return "no_claims"
    return "grade"


def grade_claims(state: GraphState) -> GraphState:
    banner("4. GRADE CLAIMS (critic)")
    context = "\n\n".join(d.page_content for d in state["documents"])
    structured_llm = llm.with_structured_output(ClaimGradeBatch)

    numbered_claims = "\n".join(f"{i+1}. {c['claim']}" for i, c in enumerate(state["claims"]))

    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a strict fact-checking critic. Given a context and a numbered list of claims, "
         "determine for EACH claim whether it is directly supported by the context. "
         "If a claim contains ANY information not present in the context, mark it not grounded. "
         "If a claim is a refusal or a statement that the context/document does not contain "
         "certain information (e.g. 'I don't know', 'the document does not mention X', 'not "
         "found in the context'), always mark it grounded=True, since it makes no unsupported "
         "factual assertion - it is describing an absence of information, not inventing one. "
         "For each claim, also set is_meta=True if the claim is merely stating that some "
         "information is absent or not mentioned in the context (e.g. 'the context does not "
         "mention X'), rather than asserting an actual positive fact. Otherwise set is_meta=False. "
         "Return a grade for every claim, in the same order, with the exact original claim text."),
        ("human", "Context:\n{context}\n\nClaims to check:\n{claims}"),
    ])
    chain = prompt | structured_llm
    result: ClaimGradeBatch = chain.invoke({"context": context, "claims": numbered_claims})

    graded: List[ClaimGrade] = [
        {"claim": g.claim, "grounded": g.grounded, "is_meta": g.is_meta, "reason": g.reason}
        for g in result.grades
    ]
    passed = sum(1 for g in graded if g["grounded"])
    print(f"Critic verdicts ({passed}/{len(graded)} grounded):")
    for i, g in enumerate(graded, 1):
        icon = "PASS" if g["grounded"] else "FAIL"
        meta_tag = " [meta]" if g["is_meta"] else ""
        print(f"   [{icon}]{meta_tag} {i}. {g['claim']}")
        print(f"          reason: {g['reason']}")

    return {**state, "claims": graded}


def route_after_claim_grading(state: GraphState) -> Literal["accept", "heal", "give_up"]:
    if all(c["grounded"] for c in state["claims"]):
        print("\n>> DECISION: all claims grounded -> ACCEPT")
        return "accept"
    if state["retry_count"] < MAX_RETRIES:
        print(f"\n>> DECISION: some claims failed, retry {state['retry_count']+1}/{MAX_RETRIES} -> HEAL")
        return "heal"
    print("\n>> DECISION: retries exhausted -> GIVE UP (partial answer)")
    return "give_up"


def heal_claims(state: GraphState) -> GraphState:
    banner("5. HEAL FAILED CLAIMS")
    healed: List[ClaimGrade] = []
    extra_docs: List[Document] = []

    for c in state["claims"]:
        if c["grounded"]:
            healed.append(c)
            continue

        print(f"Healing failed claim: {c['claim']}")
        new_docs = retriever.invoke(c["claim"])
        extra_docs.extend(new_docs)
        new_context = "\n\n".join(d.page_content for d in new_docs)

        prompt = ChatPromptTemplate.from_messages([
            ("system",
             "Rewrite the following claim so that it is fully supported by the context. "
             "Return ONLY the corrected claim itself, with no explanation or meta-commentary. "
             "If the context does not support any version of this claim, respond with exactly: "
             "UNSUPPORTED"),
            ("human", "Context:\n{context}\n\nOriginal claim:\n{claim}"),
        ])
        chain = prompt | llm | StrOutputParser()
        rewritten = chain.invoke({"context": new_context, "claim": c["claim"]}).strip()

        if rewritten == "UNSUPPORTED":
            print(f"   -> Could not find support. Dropping this claim.")
            healed.append({
                "claim": c["claim"], "grounded": False, "is_meta": False,
                "reason": "No supporting evidence found"
            })
        else:
            print(f"   -> Rewritten as: {rewritten}")
            healed.append({
                "claim": rewritten, "grounded": False, "is_meta": False, "reason": ""
            })

    seen = {d.page_content for d in state["documents"]}
    merged_docs = state["documents"] + [d for d in extra_docs if d.page_content not in seen]

    return {**state, "claims": healed, "documents": merged_docs, "retry_count": state["retry_count"] + 1}


def finalize_accept(state: GraphState) -> GraphState:
    banner("6. FINALIZE (accepted)")
    positive_claims = [c["claim"] for c in state["claims"] if not c.get("is_meta", False)]
    if not positive_claims:
        return {**state, "final_answer": REFUSAL_MESSAGE}
    final = " ".join(positive_claims)
    return {**state, "final_answer": final}


def finalize_partial(state: GraphState) -> GraphState:
    banner("6. FINALIZE (partial)")
    grounded_positive = [c["claim"] for c in state["claims"] if c["grounded"] and not c.get("is_meta", False)]
    dropped_claims = [c["claim"] for c in state["claims"] if not c["grounded"]]

    if not grounded_positive:
        final = REFUSAL_MESSAGE
    else:
        final = " ".join(grounded_positive)
        if dropped_claims:
            final += (
                "\n\n(Note: I could not verify the following in the source documents, "
                f"so I left it out: {'; '.join(dropped_claims)})"
            )
    return {**state, "final_answer": final}


def finalize_no_claims(state: GraphState) -> GraphState:
    banner("6. FINALIZE (no claims / pure refusal)")
    return {**state, "final_answer": REFUSAL_MESSAGE}


def build_graph():
    workflow = StateGraph(GraphState)
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("generate", generate)
    workflow.add_node("split_claims", split_claims)
    workflow.add_node("grade_claims", grade_claims)
    workflow.add_node("heal_claims", heal_claims)
    workflow.add_node("finalize_accept", finalize_accept)
    workflow.add_node("finalize_partial", finalize_partial)
    workflow.add_node("finalize_no_claims", finalize_no_claims)

    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "generate")
    workflow.add_edge("generate", "split_claims")

    workflow.add_conditional_edges(
        "split_claims",
        route_after_split,
        {"grade": "grade_claims", "no_claims": "finalize_no_claims"},
    )

    workflow.add_conditional_edges(
        "grade_claims",
        route_after_claim_grading,
        {"accept": "finalize_accept", "heal": "heal_claims", "give_up": "finalize_partial"},
    )
    workflow.add_edge("heal_claims", "grade_claims")
    workflow.add_edge("finalize_accept", END)
    workflow.add_edge("finalize_partial", END)
    workflow.add_edge("finalize_no_claims", END)
    return workflow.compile()


def main():
    global llm, retriever
    llm = build_llm()
    retriever = build_retriever()
    app = build_graph()

    question = input("Ask a question: ").strip()
    result = app.invoke({
        "question": question, "documents": [], "generation": "",
        "claims": [], "retry_count": 0, "final_answer": "",
    })

    print(f"\n{'#'*70}")
    print("FINAL ANSWER")
    print(f"{'#'*70}")
    print(result["final_answer"])

    print(f"\n{'#'*70}")
    print("CLAIM BREAKDOWN (for report/demo)")
    print(f"{'#'*70}")
    print(json.dumps(result["claims"], indent=2))


if __name__ == "__main__":
    main()