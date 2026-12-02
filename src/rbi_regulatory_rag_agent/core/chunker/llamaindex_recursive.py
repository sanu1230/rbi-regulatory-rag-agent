# chunker/llamaindex_recursive.py
"""Chunking strategy: LlamaIndex's SentenceSplitter.

Industry category: "recursive" chunking — splits on paragraph, then sentence,
then word boundaries up to a size budget; no awareness of the document's own
clause/heading structure. A common industry default for plain prose, used
here as the baseline comparison against structure_aware.py."""
from pathlib import Path
import hashlib
from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter

from rbi_regulatory_rag_agent.core.ingest import PageRecorder
from rbi_regulatory_rag_agent.core.chunker.common import (
    Chunk,
    group_by_document,
    build_offset_map,
    map_offsets_to_pages,
    _resolve_pdf_path,
    chunk_cache_is_valid,
    validate_chunks,
    save_cache,
    load_cache,
    MAX_CHUNK_SIZE,
    CHUNK_OVERLAP,
)

CHUNKER_VERSION = "1"  # bump when the splitting logic changes

# Reuse the same size budget as structure_aware.py (chars, not LlamaIndex's
# default tiktoken-token count) so the two strategies are comparable.
SPLITTER = SentenceSplitter(
    chunk_size=MAX_CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    tokenizer=lambda text: list(text),
)


def chunk_document(records_for_one_doc: list[PageRecorder], pdf_path: Path) -> list[Chunk]:
    """Chunks one document with LlamaIndex's SentenceSplitter, preserving page provenance."""
    if not records_for_one_doc:
        return []

    pages = sorted(records_for_one_doc, key=lambda r: r.page_number)
    doc_id = pages[0].doc_id
    source_file = pdf_path.name

    full_text, offset_map = build_offset_map(pages)
    nodes = SPLITTER.get_nodes_from_documents([Document(text=full_text)])

    chunks = []
    for index, node in enumerate(nodes):
        body = node.text.strip()
        if not body:
            continue
        page_start, page_end = map_offsets_to_pages(
            node.start_char_idx, max(node.end_char_idx - 1, node.start_char_idx), offset_map
        )
        chunks.append(
            Chunk(
                chunk_id=(
                    f"{doc_id}:"
                    f"{hashlib.sha256(source_file.encode('utf-8')).hexdigest()[:8]}:"
                    f"{index:04d}"
                ),
                text=body,
                source_file=source_file,
                doc_id=doc_id,
                page_start=page_start,
                page_end=page_end,
            )
        )

    return chunks


def chunk_corpus(records: list[PageRecorder], folder: Path, cache_file: Path) -> list[Chunk]:
    """Chunk every ingested document (LlamaIndex strategy) and return a flat list of all chunks."""
    cached = load_cache(cache_file)
    if cached is not None and chunk_cache_is_valid(cached, folder, cache_file, CHUNKER_VERSION):
        print("Loaded chunks from cache (llamaindex_recursive).")
        return cached

    grouped = group_by_document(records)
    chunks: list[Chunk] = []
    for (doc_id, _source_file), pages in grouped.items():
        pdf_path = _resolve_pdf_path(folder, doc_id, pages)

        if pdf_path is None:
            raise FileNotFoundError(
                f"Could not locate source PDF for doc_id = {doc_id} in {folder}"
            )

        chunks.extend(chunk_document(pages, pdf_path))

    validate_chunks(chunks)
    save_cache(chunks, cache_file, CHUNKER_VERSION)

    return chunks
