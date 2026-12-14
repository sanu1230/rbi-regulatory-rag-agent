"""OFFLINE indexing pipeline: corpus PDFs -> ingest -> chunk -> embed -> vector store -> manifest.

Runs only when the corpus or the index configuration changes, never per query.
Triggered by a person (CLI), a scheduled job or CI; the query agent can only *read*
the index status (see index_status), never rebuild it.

Change detection (content hashing): every PDF's SHA-256 is stored in the manifest.
On each run the current hashes and config (chunker, embedding model) are compared
with the manifest; if nothing changed the run exits without touching the index.

    python -m rbi_regulatory_rag_agent.indexing_pipeline            # build only if changed
    python -m rbi_regulatory_rag_agent.indexing_pipeline --check    # report status, change nothing
    python -m rbi_regulatory_rag_agent.indexing_pipeline --force    # rebuild regardless
"""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from rbi_regulatory_rag_agent.config import (
    DATA_FOLDER, CACHE_PATH, CHUNKS_CACHE_PATH, CHUNKS_CACHE_PATH_LLAMAINDEX, CHUNKER_STRATEGY,
    EMBEDDINGS_CACHE_PATH, EMBEDDINGS_CACHE_PATH_LLAMAINDEX, EMBEDDING_MODEL_NAME,
    VECTOR_STORE_PATH, VECTOR_COLLECTION_NAME, INDEX_MANIFEST_PATH, LLM_MODEL_NAME,
    VECTOR_BACKEND, AZURE_SEARCH_ENDPOINT, AZURE_SEARCH_INDEX
)
from rbi_regulatory_rag_agent.core.ingest import ingest_corpus
from rbi_regulatory_rag_agent.core.chunker import structure_aware, llamaindex_recursive
from rbi_regulatory_rag_agent.core.embedder import embed_corpus
from rbi_regulatory_rag_agent.core.vector_store import store_corpus

# Switchable chunking strategies. Both stay here, side by side: never remove
# one to add another; config.CHUNKER_STRATEGY just picks which runs.
CHUNKERS = {
    "structure_aware": (structure_aware.chunk_corpus, CHUNKS_CACHE_PATH, EMBEDDINGS_CACHE_PATH),
    "llamaindex_recursive": (llamaindex_recursive.chunk_corpus, CHUNKS_CACHE_PATH_LLAMAINDEX, EMBEDDINGS_CACHE_PATH_LLAMAINDEX),
}
CHUNKER_VERSIONS = {"structure_aware": structure_aware.CHUNKER_VERSION,
                    "llamaindex_recursive": llamaindex_recursive.CHUNKER_VERSION}


# ---- change detection --------------------------------------------------------

def corpus_fingerprint(folder: Path = DATA_FOLDER) -> list[dict]:
    """SHA-256 of every PDF in the corpus, sorted by file name."""
    return [
        {"source_file": pdf.name, "sha256": hashlib.sha256(pdf.read_bytes()).hexdigest()}
        for pdf in sorted(folder.glob("*.pdf"))
    ]


def aggregate_hash(files: list[dict]) -> str:
    """One hash for the whole corpus (changes if any file is added, removed or edited)."""
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode("utf-8")).hexdigest()


def read_manifest(path: Path = INDEX_MANIFEST_PATH) -> dict | None:
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def detect_changes(manifest: dict | None, current: list[dict], strategy: str, embedding_model: str,
                   chunker_version: str | None = None) -> dict:
    """Compare the corpus and config against the last build. Pure function: no I/O.
    chunker_version (when given) makes a change to the chunking code itself trigger a rebuild."""
    if manifest is None:
        return {"needs_rebuild": True, "reason": "no index has been built yet",
                "added": [s["source_file"] for s in current], "removed": [], "modified": [], "config_changed": []}

    checks = [("chunker_strategy", strategy), ("embedding_model", embedding_model)]
    if chunker_version is not None:
        checks.append(("chunker_version", chunker_version))
    config_changed = [key for key, value in checks if manifest.get(key) != value]

    if "corpus_files" in manifest:
        old = {f["source_file"]: f["sha256"] for f in manifest["corpus_files"]}
        new = {f["source_file"]: f["sha256"] for f in current}
        added = sorted(new.keys() - old.keys())
        removed = sorted(old.keys() - new.keys())
        modified = sorted(name for name in new.keys() & old.keys() if new[name] != old[name])
    else:
        # Manifest written before per-file hashes existed: only the aggregate hash is comparable.
        changed = manifest.get("corpus_manifest_sha256") != aggregate_hash(current)
        added, removed, modified = [], [], (["<unknown: legacy manifest>"] if changed else [])

    reasons = []
    if added or removed or modified:
        reasons.append(f"corpus changed ({len(added)} added, {len(removed)} removed, {len(modified)} modified)")
    if config_changed:
        reasons.append("config changed: " + ", ".join(config_changed))
    return {
        "needs_rebuild": bool(reasons),
        "reason": "; ".join(reasons) or "index is up to date",
        "added": added, "removed": removed, "modified": modified, "config_changed": config_changed,
    }


def index_status(strategy: str = CHUNKER_STRATEGY) -> dict:
    """READ-ONLY summary of the index: when it was built, how big it is, and whether it is stale."""
    manifest = read_manifest()
    changes = detect_changes(manifest, corpus_fingerprint(), strategy, EMBEDDING_MODEL_NAME, CHUNKER_VERSIONS[strategy])
    return {
        "built_at_utc": manifest.get("created_at_utc") if manifest else None,
        "document_count": manifest.get("corpus_file_count") if manifest else 0,
        "chunk_count": manifest.get("vector_store_record_count") if manifest else 0,
        "chunker_strategy": manifest.get("chunker_strategy") if manifest else None,
        "embedding_model": manifest.get("embedding_model") if manifest else None,
        "up_to_date": not changes["needs_rebuild"],
        **changes,
    }


# ---- build -------------------------------------------------------------------

def build_index(strategy: str = CHUNKER_STRATEGY):
    """Ingest, chunk, embed and store the whole corpus, then write the manifest.

    Each stage keeps its own content-keyed cache, so unchanged pages and chunks
    are not re-parsed or re-embedded."""
    if strategy not in CHUNKERS:
        raise ValueError(f"Unknown chunking strategy {strategy!r}; choose from {sorted(CHUNKERS)}")

    records = ingest_corpus(DATA_FOLDER, CACHE_PATH)
    print(f"Total Pages in Record : {len(records)}")
    chunk_corpus_fn, chunks_cache_path, embeddings_cache_path = CHUNKERS[strategy]
    chunks = chunk_corpus_fn(records, DATA_FOLDER, chunks_cache_path)
    print(f"Total Chunks ({strategy}) : {len(chunks)}\n")

    embeddings = embed_corpus(chunks, embeddings_cache_path, EMBEDDING_MODEL_NAME)
    if VECTOR_BACKEND == "azure_search":
        from rbi_regulatory_rag_agent.core.azure_search_store import store_corpus_azure
        collection = store_corpus_azure(embeddings, chunks, AZURE_SEARCH_ENDPOINT, AZURE_SEARCH_INDEX)
    else:
        collection = store_corpus(embeddings, chunks, VECTOR_STORE_PATH, VECTOR_COLLECTION_NAME)
    print(f"Vector-store records : {collection.count()}")
    write_manifest(strategy, records, chunks, embeddings, collection.count())
    return records, chunks, embeddings, collection


def write_manifest(strategy, records, chunks, embeddings, vector_count, path: Path = INDEX_MANIFEST_PATH):
    """Persist non-secret build metadata, including per-file hashes for the next change check."""
    corpus_files = corpus_fingerprint()
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "chunker_strategy": strategy,
        "chunker_version": CHUNKER_VERSIONS[strategy],
        "embedding_model": EMBEDDING_MODEL_NAME,
        "llm_model_configured": LLM_MODEL_NAME,
        "corpus_file_count": len(corpus_files),
        "corpus_manifest_sha256": aggregate_hash(corpus_files),
        "corpus_files": corpus_files,
        "page_record_count": len(records),
        "chunk_count": len(chunks),
        "embedding_count": len(embeddings),
        "vector_store_collection": VECTOR_COLLECTION_NAME,
        "vector_backend": VECTOR_BACKEND,
        "azure_search_index": AZURE_SEARCH_INDEX if VECTOR_BACKEND == "azure_search" else None,
        "vector_store_record_count": vector_count,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with temp_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
    temp_path.replace(path)  # atomic: a crash never leaves a half-written manifest
    print(f"Index manifest : {path}")


def run(strategy: str = CHUNKER_STRATEGY, force: bool = False) -> bool:
    """Rebuild the index only if the corpus or config changed (or force=True). Returns True if rebuilt."""
    status = index_status(strategy)
    if not force and status["up_to_date"]:
        print(f"No changes since {status['built_at_utc']}: index is up to date, nothing to do.")
        return False
    print(f"Rebuilding index: {'forced' if force else status['reason']}")
    build_index(strategy)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline indexing pipeline for the RBI corpus.")
    parser.add_argument("--strategy", choices=sorted(CHUNKERS), default=CHUNKER_STRATEGY)
    parser.add_argument("--check", action="store_true", help="Only report whether the index is stale.")
    parser.add_argument("--force", action="store_true", help="Rebuild even if nothing changed.")
    args = parser.parse_args()

    if args.check:
        print(json.dumps(index_status(args.strategy), indent=2))
        return
    run(strategy=args.strategy, force=args.force)


if __name__ == "__main__":
    main()
