from rbi_regulatory_rag_agent.core.embedder import Embedding
from rbi_regulatory_rag_agent.core.chunker import Chunk
import chromadb
from pathlib import Path

def get_collection(store_path: Path, collection_name: str) -> chromadb.Collection:
    """Opens (or creates) a persistent Chroma collection on disk."""
    client = chromadb.PersistentClient(path=str(store_path))
    return client.get_or_create_collection(name=collection_name, metadata={"hnsw:space": "cosine"})


def add_embeddings(collection: chromadb.Collection, embeddings: list[Embedding], chunks: list[Chunk]) -> None:
    """Upserts each embedding's vector into the collection, keyed by chunk_id, with chunk metadata attached."""
    chunks_by_id = {chunk.chunk_id: chunk for chunk in chunks}

    ids = []
    vectors = []
    metadatas = []
    documents = []

    for embedding in embeddings:
        chunk = chunks_by_id[embedding.chunk_id]
        ids.append(embedding.chunk_id)
        vectors.append(embedding.vector)
        metadatas.append({
            "doc_id": chunk.doc_id,
            "source_file": chunk.source_file,
            "page_start": chunk.page_start,
            "page_end": chunk.page_end,
        })
        documents.append(chunk.text)

    collection.upsert(ids=ids, embeddings=vectors, metadatas=metadatas, documents=documents)


def validate_store(collection: chromadb.Collection, expected_count: int) -> None:
    """Raises if the collection's count doesn't match what was just upserted."""
    actual_count = collection.count()
    if actual_count != expected_count:
        raise ValueError(
            f"Vector store count mismatch: expected {expected_count}, got {actual_count}"
        )

def store_corpus(embeddings: list[Embedding], chunks: list[Chunk], store_path: Path, collection_name: str) -> chromadb.Collection:
    """Wipes any existing collection of this name and stores every embedding fresh, with chunk metadata attached.

    Wiped rather than upserted-in-place because switching chunker strategy (or growing the
    corpus) changes which chunk IDs exist; upsert alone never removes IDs left over from a
    previous run, so the collection would silently accumulate stale chunks."""
    client = chromadb.PersistentClient(path=str(store_path))
    existing = client.list_collections()
    existing_names = {
        item if isinstance(item, str) else item.name
        for item in existing
    }
    if collection_name in existing_names:
        client.delete_collection(name=collection_name)
    collection = client.get_or_create_collection(name=collection_name, metadata={"hnsw:space": "cosine"})
    add_embeddings(collection, embeddings, chunks)
    validate_store(collection, expected_count=len(embeddings))
    return collection
