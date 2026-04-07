# rag/retriever.py
"""
RAG Retriever
- Loads a local FAISS index built from SEC filings
- Returns top-k relevant chunks for a query
"""

import os
import pickle
from pathlib import Path
from typing import Optional

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from config.settings import settings

_model: Optional[SentenceTransformer] = None
_index: Optional[faiss.Index]         = None
_chunks: Optional[list[str]]          = None


def _load_model() -> SentenceTransformer:
    global _model
    if _model is None:
        print("[RAG] Loading embedding model…")
        _model = SentenceTransformer(settings.EMBEDDING_MODEL)
    return _model


def _load_index() -> tuple[faiss.Index, list[str]]:
    global _index, _chunks
    if _index is None:
        index_path  = settings.FAISS_INDEX_PATH / "index.faiss"
        chunks_path = settings.FAISS_INDEX_PATH / "chunks.pkl"

        if not index_path.exists():
            print("[RAG] No FAISS index found. Run scripts/build_rag_index.py first.")
            return None, []

        _index  = faiss.read_index(str(index_path))
        with open(chunks_path, "rb") as f:
            _chunks = pickle.load(f)

    return _index, _chunks


def retrieve_context(query: str, top_k: int = 5) -> str:
    """Return concatenated top-k relevant document chunks."""
    index, chunks = _load_index()
    if index is None or not chunks:
        return "No filing context available. Run build_rag_index.py to index SEC filings."

    model   = _load_model()
    q_emb   = model.encode([query], normalize_embeddings=True).astype("float32")
    _, idxs = index.search(q_emb, top_k)

    results = []
    for i in idxs[0]:
        if 0 <= i < len(chunks):
            results.append(chunks[i])

    return "\n\n---\n\n".join(results) if results else "No relevant context found."
