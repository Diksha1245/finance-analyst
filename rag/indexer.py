# rag/indexer.py
"""
Build a FAISS index from SEC filings stored in data/filings/
Run this once (or when you add new filings).

Usage:
    python -m rag.indexer
"""

import os
import pickle
import re
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from config.settings import settings


CHUNK_SIZE   = 512   # characters
CHUNK_OVERLAP = 64


def _read_filings(filings_dir: Path) -> list[tuple[str, str]]:
    """Returns list of (filename, text) tuples."""
    docs = []
    for ext in ("*.txt", "*.htm", "*.html"):
        for fp in filings_dir.rglob(ext):
            try:
                text = fp.read_text(encoding="utf-8", errors="ignore")
                # Strip HTML tags
                text = re.sub(r"<[^>]+>", " ", text)
                text = re.sub(r"\s+", " ", text).strip()
                if len(text) > 200:
                    docs.append((fp.name, text))
            except Exception as e:
                print(f"  Skipping {fp.name}: {e}")
    return docs


def _chunk_text(text: str) -> list[str]:
    """Split text into overlapping chunks."""
    chunks = []
    start  = 0
    while start < len(text):
        end = start + CHUNK_SIZE
        chunks.append(text[start:end])
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


def build_index():
    print("[Indexer] Reading filings…")
    settings.FAISS_INDEX_PATH.mkdir(parents=True, exist_ok=True)
    settings.FILINGS_DIR.mkdir(parents=True, exist_ok=True)

    docs   = _read_filings(settings.FILINGS_DIR)
    if not docs:
        print("[Indexer] No filings found in", settings.FILINGS_DIR)
        print("  Run: python scripts/download_filings.py AAPL TSLA MSFT")
        return

    print(f"[Indexer] Found {len(docs)} documents. Chunking…")
    all_chunks = []
    for name, text in docs:
        chunks = _chunk_text(text)
        all_chunks.extend(chunks)
        print(f"  {name}: {len(chunks)} chunks")

    print(f"[Indexer] Total chunks: {len(all_chunks)}. Embedding…")
    model      = SentenceTransformer(settings.EMBEDDING_MODEL)
    embeddings = model.encode(all_chunks, show_progress_bar=True, normalize_embeddings=True)
    embeddings = np.array(embeddings, dtype="float32")

    print("[Indexer] Building FAISS index…")
    dim   = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)   # Inner product = cosine on normalised vecs
    index.add(embeddings)

    faiss.write_index(index, str(settings.FAISS_INDEX_PATH / "index.faiss"))
    with open(settings.FAISS_INDEX_PATH / "chunks.pkl", "wb") as f:
        pickle.dump(all_chunks, f)

    print(f"[Indexer] Done. Index saved to {settings.FAISS_INDEX_PATH}")


if __name__ == "__main__":
    build_index()
