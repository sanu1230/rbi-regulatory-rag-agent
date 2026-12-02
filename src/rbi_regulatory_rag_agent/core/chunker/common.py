# chunker/common.py
"""Shared infrastructure used by every chunking strategy: the Chunk record
itself, page/offset bookkeeping, PDF resolution, validation, and the on-disk
cache. Strategy-specific splitting logic lives in its own module
(structure_aware.py, llamaindex_recursive.py, ...), not here."""
from pathlib import Path
from dataclasses import dataclass
import json

from rbi_regulatory_rag_agent.core.ingest import PageRecorder

# The size budget every strategy is held to, so comparisons between them (via
# evaluate.py) differ on splitting logic, not on an unrelated size parameter.
MAX_CHUNK_SIZE = 1800  # characters (~450 tokens) — stays under BGE's 512-token limit
CHUNK_OVERLAP = 150


@dataclass
class Chunk:
    chunk_id: str
    text: str
    source_file: str
    doc_id: str
    page_start: int
    page_end: int


def group_by_document(records: list[PageRecorder]) -> dict[tuple[str, str], list[PageRecorder]]:
    """Groups by content ID and source filename, preserving page order.

    Identical PDFs with different filenames remain separate documents so their
    page records and source citations cannot be accidentally combined.
    """
    grouped = {}
    for record in records:
        grouped.setdefault((record.doc_id, record.source_file), []).append(record)
    return grouped


def _meta_path(cache_file: Path) -> Path:
    return Path(str(cache_file) + ".meta.json")


def chunk_cache_is_valid(cached: list["Chunk"], folder: Path, cache_file: Path | None = None,
                         version: str | None = None) -> bool:
    """Validate the corpus files, the chunk ID format and, when given, the chunker version
    (so a change to the chunking code invalidates chunks cut by the old code)."""
    from rbi_regulatory_rag_agent.core.ingest import cache_is_valid

    if not cached or not cache_is_valid(cached, folder):
        return False
    if version is not None and cache_file is not None:
        meta = _meta_path(cache_file)
        try:
            if json.loads(meta.read_text(encoding="utf-8")).get("chunker_version") != version:
                return False
        except (OSError, json.JSONDecodeError):
            return False

    import hashlib

    for chunk in cached:
        source_key = hashlib.sha256(chunk.source_file.encode("utf-8")).hexdigest()[:8]
        if not chunk.chunk_id.startswith(f"{chunk.doc_id}:{source_key}:"):
            return False
    return True


def build_offset_map(pages: list[PageRecorder]) -> tuple[str, list[tuple[int, int]]]:
    """Concatenates page texts into one string and returns the string plus a list of (char_start, page_number) boundaries."""
    full_text = ""
    offset_map = []
    current_offset = 0
    for page in pages:
        offset_map.append((current_offset, page.page_number))
        full_text += page.text + "\n"
        current_offset += len(page.text) + 1
    return full_text, offset_map


def map_offsets_to_pages(char_start: int, char_end: int, offset_map: list[tuple[int, int]]) -> tuple[int, int]:
    """Resolves a character span back to the page(s) it falls on."""
    def page_for_offset(pos: int) -> int:
        page = offset_map[0][1]
        for offset, page_num in offset_map:
            if offset <= pos:
                page = page_num
            else:
                break
        return page
    return page_for_offset(char_start), page_for_offset(char_end)


def _resolve_pdf_path(folder: Path, doc_id: str, pages: list[PageRecorder]) -> Path:
    """Finds the PDF associated with a document's page records."""
    # Preferred : PageRecorder carries the original filename, relative to folder
    for page in pages:
        source_file = getattr(page, "source_file", None)
        if source_file:
            candidate = folder / source_file
            if candidate.exists():
                return candidate

    # Fallback: Use doc_id as filename stem.
    candidate = folder / f"{doc_id}.pdf"
    if candidate.exists():
        return candidate

    # Last resort: match by stem anywher in the folder
    for path in folder.rglob("*.pdf"):
        if path.stem == doc_id:
            return path


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def validate_chunks(chunks: list[Chunk]) -> None:
    """Raises if chunk records violate basic structural invariants."""
    if not chunks:
        raise ValueError(
            f"No chunks were produced."
        )

    seen_ids: set[str] = set()

    for chunk in chunks:
        if not chunk.chunk_id:
            raise ValueError(f"Chunk has empty chunk_id: {chunk}")

        if chunk.chunk_id in seen_ids:
            raise ValueError(f"Duplicate chunk_id: {chunk.chunk_id}")
        seen_ids.add(chunk.chunk_id)

        if not chunk.text or not chunk.text.strip():
            raise ValueError(f"Chunk has empty text: {chunk.chunk_id}")

        if not chunk.doc_id:
            raise ValueError(f"Chunk has empty doc_id: {chunk.chunk_id}")

        if not chunk.source_file:
            raise ValueError(f"Chunk has empty source_file: {chunk.chunk_id}")

        if chunk.page_start < 1 or chunk.page_end < 1:
            raise ValueError(
                f"Invalid page range for {chunk.chunk_id}: "
                f"{chunk.page_start}-{chunk.page_end}"
            )

        if chunk.page_end < chunk.page_start:
            raise ValueError(
                f"Page end precedes page start for {chunk.chunk_id}: "
                f"{chunk.page_start}-{chunk.page_end}"
            )


def save_cache(chunks: list[Chunk], cache_file: Path, version: str | None = None) -> None:
    """Saves a list of Chunk objects to a JSON cache file (plus the chunker version, if given)."""
    cache_file = Path(cache_file)
    if version is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        _meta_path(cache_file).write_text(json.dumps({"chunker_version": version}), encoding="utf-8")

    cache_file.parent.mkdir(parents=True, exist_ok=True)

    payload = [chunk.__dict__ for chunk in chunks]

    temp_file = cache_file.with_suffix(cache_file.suffix + ".tmp")
    with temp_file.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    temp_file.replace(cache_file)


def load_cache(cache_file: Path) -> list[Chunk] | None:
    """Loads cached Chunk objects, or None if no cache exists yet."""
    cache_file = Path(cache_file)
    if not cache_file.exists():
        return None
    try:
        with cache_file.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        import logging
        logging.warning("Ignoring unreadable chunk cache %s: %s", cache_file, exc)
        return None
    return [Chunk(**d) for d in data]
