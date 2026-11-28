"""Shared fixtures: a tiny in-memory Chroma collection and a fake embedding model (no downloads, no API)."""
import uuid

import chromadb
import numpy as np
import pytest

DOCS = [
    # (chunk_id, source_file, page_start, page_end, text, vector)
    ("k1", "KYC.pdf", 3, 4, "KYC requires officially valid documents.", [1.0, 0.0, 0.0]),
    ("k2", "KYC.pdf", 5, 5, "Periodic updation of KYC every two years.", [0.9, 0.1, 0.0]),
    ("l1", "Lending.pdf", 2, 2, "Digital lenders must disclose APR upfront.", [0.0, 1.0, 0.0]),
]


class FakeEmbedder:
    """Maps any query to the KYC direction so search results are deterministic."""

    def encode(self, text):
        return np.array([1.0, 0.05, 0.0])


@pytest.fixture
def collection():
    client = chromadb.EphemeralClient()
    col = client.create_collection(f"test_{uuid.uuid4().hex}", metadata={"hnsw:space": "cosine"})
    col.add(
        ids=[d[0] for d in DOCS],
        embeddings=[d[5] for d in DOCS],
        documents=[d[4] for d in DOCS],
        metadatas=[{"doc_id": d[1], "source_file": d[1], "page_start": d[2], "page_end": d[3]} for d in DOCS],
    )
    return col


@pytest.fixture
def embedder():
    return FakeEmbedder()
