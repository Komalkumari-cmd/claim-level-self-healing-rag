"""
Loads every PDF / .txt / .md file from ./docs, splits into chunks, embeds them
locally (no API calls, no rate limits), and persists a Chroma vector store.

Run once (and again any time you change the docs/ folder):
    python ingest.py
"""

import os
import sys
import glob

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from rag_common import PERSIST_DIR, COLLECTION_NAME

DOCS_DIR = "./docs"


def load_documents(docs_dir: str):
    documents = []
    for path in glob.glob(os.path.join(docs_dir, "**", "*"), recursive=True):
        if os.path.isdir(path):
            continue
        lower = path.lower()
        if lower.endswith(".pdf"):
            documents.extend(PyPDFLoader(path).load())
            print(f"Loaded PDF: {path}")
        elif lower.endswith(".txt") or lower.endswith(".md"):
            documents.extend(TextLoader(path, encoding="utf-8").load())
            print(f"Loaded text: {path}")
    return documents


def main():
    docs = load_documents(DOCS_DIR)
    if not docs:
        print(f"No documents found in {DOCS_DIR}/. Add PDF/.txt/.md files there first.")
        sys.exit(1)
    print(f"\nLoaded {len(docs)} raw document(s)")

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = splitter.split_documents(docs)
    print(f"Split into {len(chunks)} chunks")

    print("Loading local embedding model (first run downloads it, ~90MB)...")
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    print("Embedding all chunks locally (no rate limits, may take a minute)...")
    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=PERSIST_DIR,
    )
    print(f"\nPersisted vector store to {PERSIST_DIR}/  (collection: {COLLECTION_NAME})")


if __name__ == "__main__":
    main()