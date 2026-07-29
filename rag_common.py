"""
Shared setup used by ingest.py, self_healing_rag.py, claim_level_self_healing_rag.py,
eval.py and app.py — keeps the vector store config in one place.

LLM: Groq (free tier, 14,400 requests/day, no credit card) - get a key at
     https://console.groq.com
Embeddings: local HuggingFace sentence-transformers model - runs on your own
     machine, no API calls, no rate limits, no daily cap.
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

PERSIST_DIR = "./chroma_db_local"
COLLECTION_NAME = "my_docs"


def build_llm():
    return ChatGroq(model="llama-3.3-70b-versatile", temperature=0)


def build_retriever(k: int = 4):
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=PERSIST_DIR,
    )
    return vectorstore.as_retriever(search_kwargs={"k": k})