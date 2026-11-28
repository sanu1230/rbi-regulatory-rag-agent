from pathlib import Path
from dataclasses import dataclass
import json
import hashlib
import logging
import numpy as np
from sentence_transformers import SentenceTransformer

from rbi_regulatory_rag_agent.core.chunker import Chunk

"""
BAAI/bge-small-en-v1.5, 
BAAI/bge-large-en-v1.5, 
intfloat/e5-large-v2, 
sentence-transformers/all-MiniLM-L6-v2, 
nomic-ai/nomic-embed-text-v1.5, 
mixedbread-ai/mxbai-embed-large-v1
"""

@dataclass
class Embedding:
    chunk_id: str
    doc_id: str
    vector: list[float]
    model_name: str
    text_hash: str = ""


def load_model(model_name: str) -> SentenceTransformer:
    """Loads the embedding model by name"""
    return SentenceTransformer(model_name)


def embed_chunks(chunks: list[Chunk], model: SentenceTransformer, model_name: str) -> list[Embedding]:
    """Embeds each chunk's text, preserving chunk/doc provenance."""
    texts = [chunk.text for chunk in chunks]
    vectors = model.encode(texts)

    return [
        Embedding(
            chunk_id=chunk.chunk_id,
            doc_id=chunk.doc_id,
            vector=vector.tolist(),
            model_name=model_name,
            text_hash=hashlib.sha256(chunk.text.encode("utf-8")).hexdigest(),
        )
        for chunk, vector in zip(chunks, vectors)
    ]


def validate_embeddings(embeddings: list[Embedding]) -> None:
    """Raises if embedding records violate basic structural invariants."""
    if not embeddings:
        raise ValueError("No embeddings were produced.")

    seen_ids: set[str] = set()
    expected_dim = len(embeddings[0].vector)

    for embedding in embeddings:
        if not embedding.chunk_id:
            raise ValueError(f"Embedding has empty chunk_id: {embedding}")

        if embedding.chunk_id in seen_ids:
            raise ValueError(f"Duplicate chunk_id: {embedding.chunk_id}")
        seen_ids.add(embedding.chunk_id)

        if not embedding.doc_id:
            raise ValueError(f"Embedding has empty doc_id: {embedding.chunk_id}")

        if not embedding.vector:
            raise ValueError(f"Embedding has empty vector: {embedding.chunk_id}")

        if len(embedding.vector) != expected_dim:
            raise ValueError(
                f"Inconsistent vector dimension for {embedding.chunk_id}: "
                f"expected {expected_dim}, got {len(embedding.vector)}"
            )

        if any(not np.isfinite(v) for v in embedding.vector):
            raise ValueError(f"Embedding has NaN/Inf values: {embedding.chunk_id}")


def save_cache(embeddings: list[Embedding], cache_file: Path) -> None:
    """Saves a list of Embedding objects to a JSON cache file."""
    cache_file = Path(cache_file)
    cache_file.parent.mkdir(parents=True, exist_ok=True)

    payload = [embedding.__dict__ for embedding in embeddings]

    temp_file = cache_file.with_suffix(cache_file.suffix + ".tmp")
    with temp_file.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    temp_file.replace(cache_file)


def load_cache(cache_file: Path) -> list[Embedding] | None:
    """Loads cached Embedding objects, or None if no cache exists yet."""
    cache_file = Path(cache_file)
    if not cache_file.exists():
        return None
    try:
        with cache_file.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        logging.warning("Ignoring unreadable embedding cache %s: %s", cache_file, exc)
        return None
    return [Embedding(**d) for d in data]


def cache_is_valid(cached: list[Embedding], chunks: list[Chunk], model_name: str) -> bool:
    """True if the cache's chunk_ids and model_name match the current chunks exactly."""
    if not cached or cached[0].model_name != model_name:
        return False
    cached_hashes = {e.chunk_id: e.text_hash for e in cached}
    current_hashes = {
        chunk.chunk_id: hashlib.sha256(chunk.text.encode("utf-8")).hexdigest()
        for chunk in chunks
    }
    return cached_hashes == current_hashes


def embed_corpus(chunks: list[Chunk], cache_file: Path, model_name: str) -> list[Embedding]:
    """Embeds every chunk and returns a flat list of embeddings, reusing the cache when nothing changed."""
    cached = load_cache(cache_file)
    if cached is not None and cache_is_valid(cached, chunks, model_name):
        print("Loaded embeddings from cache.")
        return cached

    model = load_model(model_name)
    embeddings = embed_chunks(chunks, model, model_name)

    validate_embeddings(embeddings)
    save_cache(embeddings, cache_file)

    return embeddings











"""
embed_corpus(chunks, cache_file, model_name)
├── load_cache(cache_file)
├── cache_is_valid(cached, chunks)        [compare model, chunk IDs, and chunk-text hashes]
│   └── cache hit → return cached
└── cache miss →
    ├── load_model(model_name)            [SentenceTransformer, e.g. bge-small-en-v1.5]
    ├── for each chunk:
    │   └── model.encode(chunk.text) → vector
    │       └── wrap into Embedding(chunk_id, doc_id, vector, model_name)
    ├── validate_embeddings(embeddings)   [vector dim matches model, no NaNs, count == len(chunks)]
    ├── save_cache(embeddings, cache_file)
    └── return embeddings

"""
