"""
Self-Healing RAG Pipeline (whole-answer grounding)
====================================================

retrieve -> generate -> grade_grounding --+--> respond (grounded)
                ^                          |
                |                          +--> rewrite_query --> retrieve (loop, max N retries)
                |                          |
                +--------------------------+--> respond_no_info (retries exhausted)

Run:
    python ingest.py          # once, to build the vector store
    python self_healing_rag.py
"""

from typing import List, TypedDict, Literal

from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from langgraph.graph import StateGraph, END

from rag_common import build_llm, build_retriever

MAX_RETRIES = 2


class GraphState(TypedDict):
    question: str
    rewritten_question: str
    documents: List[Document]
    generation: str
    grounded: bool
    retry_count: int


llm = None
retriever = None


class GroundingGrade(BaseModel):
    grounded: bool = Field(description="True if the answer is fully supported by the provided context")
    reason: str = Field(description="One sentence explaining the verdict")


def retrieve(state: GraphState) -> GraphState:
    query = state.get("rewritten_question") or state["question"]
    docs = retriever.invoke(query)
    print(f"[retrieve] query={query!r} -> {len(docs)} docs")
    return {**state, "documents": docs}


def generate(state: GraphState) -> GraphState:
    context = "\n\n".join(d.page_content for d in state["documents"])
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Answer the question using ONLY the context below. "
         "If the context does not contain the answer, say you don't know. "
         "Do not use outside knowledge.\n\nContext:\n{context}"),
        ("human", "{question}"),
    ])
    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({"context": context, "question": state["question"]})
    print(f"[generate] answer={answer[:100]!r}...")
    return {**state, "generation": answer}


def grade_grounding(state: GraphState) -> GraphState:
    context = "\n\n".join(d.page_content for d in state["documents"])
    structured_llm = llm.with_structured_output(GroundingGrade)
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a strict fact-checking critic. Given a context and a generated answer, "
         "determine if EVERY claim in the answer is directly supported by the context. "
         "If the answer contains any information not present in the context, mark it as not grounded. "
         "If the answer is a refusal (e.g. 'I don't know' or 'I don't have enough information'), "
         "always mark it as grounded=True, since a refusal makes no unsupported claims."),
        ("human", "Context:\n{context}\n\nAnswer to check:\n{generation}"),
    ])
    chain = prompt | structured_llm
    grade: GroundingGrade = chain.invoke({"context": context, "generation": state["generation"]})
    print(f"[critic] grounded={grade.grounded} reason={grade.reason!r}")
    return {**state, "grounded": grade.grounded}


def rewrite_query(state: GraphState) -> GraphState:
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Rewrite the user's question to be clearer and more specific for a semantic "
         "search retriever, based on the fact that the previous retrieval did not "
         "produce a well-grounded answer. Return ONLY the rewritten question."),
        ("human", "{question}"),
    ])
    chain = prompt | llm | StrOutputParser()
    new_question = chain.invoke({"question": state["question"]}).strip()
    print(f"[rewrite_query] new query={new_question!r}")
    return {**state, "rewritten_question": new_question, "retry_count": state["retry_count"] + 1}


def respond_no_info(state: GraphState) -> GraphState:
    return {**state, "generation": "I don't have enough information in the available documents to answer that."}


def route_after_grading(state: GraphState) -> Literal["accept", "retry", "give_up"]:
    if state["grounded"]:
        return "accept"
    if state["retry_count"] < MAX_RETRIES:
        return "retry"
    return "give_up"


def build_graph():
    workflow = StateGraph(GraphState)
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("generate", generate)
    workflow.add_node("grade_grounding", grade_grounding)
    workflow.add_node("rewrite_query", rewrite_query)
    workflow.add_node("respond_no_info", respond_no_info)

    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "generate")
    workflow.add_edge("generate", "grade_grounding")
    workflow.add_conditional_edges(
        "grade_grounding",
        route_after_grading,
        {"accept": END, "retry": "rewrite_query", "give_up": "respond_no_info"},
    )
    workflow.add_edge("rewrite_query", "retrieve")
    workflow.add_edge("respond_no_info", END)
    return workflow.compile()


def main():
    global llm, retriever
    llm = build_llm()
    retriever = build_retriever()
    app = build_graph()

    question = input("Ask a question: ").strip()
    result = app.invoke({
        "question": question, "rewritten_question": "", "documents": [],
        "generation": "", "grounded": False, "retry_count": 0,
    })
    print("\n=== FINAL ANSWER ===")
    print(result["generation"])


if __name__ == "__main__":
    main()