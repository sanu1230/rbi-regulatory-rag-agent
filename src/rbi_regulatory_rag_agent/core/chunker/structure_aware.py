# chunker/structure_aware.py
"""Chunking strategy: custom clause/heading-boundary-aware chunker. Detects
clause/sub-clause/heading boundaries directly from the document's own
numbering (never from PDF bookmarks), merges consecutive clauses up to
MAX_CHUNK_SIZE without ever splitting a clause itself, and prepends a
deterministic chapter/section breadcrumb to each chunk so it stays
self-describing in isolation.

Industry category: "structure-aware" chunking — follows headings/sections,
best suited to heavily structured documents like RBI circulars."""
import re
import hashlib
from pathlib import Path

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

BREADCRUMB_RESERVE = 200  # headroom reserved for the prepended heading breadcrumb
BODY_BUDGET = MAX_CHUNK_SIZE - BREADCRUMB_RESERVE

# Boundary detection relies on clean_text (ingest.py) preserving line breaks: a
# clause's own defining number ("5.12", "(a)") reliably starts a line in the
# source PDF, while an inline reference to that same number elsewhere in a
# sentence does not. Matching ^ against line starts is what lets these regexes
# tell "this clause begins here" apart from "this text merely cites it".
#
# Case-sensitive on purpose: a real heading is always capitalized ("CHAPTER I",
# "Section I"); an inline body-prose reference to "section 31A" word-wrapped
# to start a line is lowercase, so staying case-sensitive avoids mistaking it
# for a heading.
_HEADING_RE = re.compile(r"^(?:CHAPTER|SECTION|Section|PART|Part|ANNEX(?:URE)?|Annex(?:ure)?)\b")
_DECIMAL_CLAUSE_RE = re.compile(r"^\d{1,3}[A-Z]?\.\d{1,3}(?:\.\d{1,3}){0,2}\.?(?=\s|$)")
_SIMPLE_NUMBERED_RE = re.compile(r"^\d{1,3}[A-Z]?\.(?=\s|$)")
_LETTERED_RE = re.compile(r"^\([a-z]{1,4}\)(?=\s|$)")
_FAQ_RE = re.compile(r"^Query\s+\d+[A-Z]?\.?(?=\s|$)")
_BOUNDARY_PATTERNS = [_HEADING_RE, _DECIMAL_CLAUSE_RE, _SIMPLE_NUMBERED_RE, _LETTERED_RE, _FAQ_RE]

# A Table of Contents entry ("Section I Introduction ..................... 3")
# starts exactly like a real heading or numbered clause. Its giveaway is a
# trailing page number — either a dot-leader run ending in a number, or (in
# ToCs that skip dot-leaders entirely) a line that is just a bare number on
# its own. A long ToC entry can wrap across 2-3 raw lines before that number
# appears, so this is checked against a short lookahead window, not just the
# triggering line itself.
_TOC_SIGNAL_RE = re.compile(r"(\.{4,}\s*\d{1,4}\s*$)|(^\d{1,4}\s*$)", re.MULTILINE)


def _is_heading_line(line: str) -> bool:
    return bool(_HEADING_RE.match(line))


def _is_boundary_line(line: str, lookahead: str = "") -> bool:
    if _TOC_SIGNAL_RE.search(line) or _TOC_SIGNAL_RE.search(lookahead):
        return False
    return any(pattern.match(line) for pattern in _BOUNDARY_PATTERNS)


def _split_fixed(text: str, base_offset: int, chunk_size: int, overlap: int) -> list[tuple[str, int, int]]:
    """Splits text into size-bounded pieces, snapping to word boundaries.
    Returns (piece_text, abs_char_start, abs_char_end), with positions translated
    back into the full document's offset space via base_offset. True last resort,
    only used when a single clause-level unit is itself still oversized."""
    pieces = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            space = text.rfind(" ", start, end)
            if space > start:
                end = space
        pieces.append((text[start:end], base_offset + start, base_offset + end))
        if end >= len(text):
            # Reached the end of the text — stop, instead of re-emitting an
            # ever-shrinking tail slice (start+1, start+2, ...) each time this
            # last window is re-approached.
            break
        start = max(end - overlap, start + 1)
    return pieces


def _find_clause_boundaries(full_text: str) -> list[tuple[int, bool, str]]:
    """Scans full_text line by line and returns (char_offset, is_heading, line_text)
    for every line that starts a new clause, sub-clause, heading, or FAQ entry."""
    raw_lines = full_text.splitlines(keepends=True)
    stripped_lines = [line.rstrip("\n") for line in raw_lines]

    boundaries = []
    offset = 0
    for i, line in enumerate(stripped_lines):
        lookahead = "\n".join(stripped_lines[i + 1 : i + 3])
        if _is_boundary_line(line, lookahead):
            boundaries.append((offset, _is_heading_line(line), line))
        offset += len(raw_lines[i])

    if not boundaries or boundaries[0][0] != 0:
        boundaries.insert(0, (0, False, ""))
    return boundaries


def _build_atomic_units(full_text: str, boundaries: list[tuple[int, bool, str]]) -> list[tuple[str, int, int, str | None]]:
    """Slices full_text into atomic clause-level units between consecutive
    boundaries, tracking the current chapter/section breadcrumb as headings
    are passed. Each unit is never split further."""
    units = []
    current_heading = None
    for i, (char_start, is_heading, line_text) in enumerate(boundaries):
        char_end = boundaries[i + 1][0] if i + 1 < len(boundaries) else len(full_text)
        unit_text = full_text[char_start:char_end]
        if is_heading:
            # The heading's descriptive title is often the very next non-blank
            # line (e.g. "CHAPTER I" / "PRELIMINARY" rendered as separate lines
            # in the source PDF), so pull a short lookahead for the breadcrumb.
            title_line = next((l.strip() for l in unit_text.splitlines()[1:3] if l.strip()), "")
            current_heading = f"{line_text.strip()} {title_line}".strip()
        units.append((unit_text, char_start, char_end, current_heading))
    return units


def _merge_units(units: list[tuple[str, int, int, str | None]]) -> list[tuple[str, int, int, str | None]]:
    """Greedily packs consecutive atomic units into groups up to BODY_BUDGET,
    never splitting a unit, and starting a new group whenever the breadcrumb
    heading changes so each group's heading stays accurate."""
    groups = []
    group_text, group_start, group_end, group_heading = None, None, None, None

    for unit_text, char_start, char_end, heading in units:
        if group_text is None:
            group_text, group_start, group_end, group_heading = unit_text, char_start, char_end, heading
            continue
        if heading == group_heading and len(group_text) + len(unit_text) <= BODY_BUDGET:
            group_text += unit_text
            group_end = char_end
        else:
            groups.append((group_text, group_start, group_end, group_heading))
            group_text, group_start, group_end, group_heading = unit_text, char_start, char_end, heading

    if group_text is not None:
        groups.append((group_text, group_start, group_end, group_heading))
    return groups


def split_text(full_text: str, offset_map: list[tuple[int, int]]) -> list[tuple[str, int, int]]:
    """Splits full_text into clause-aware chunks: detects clause/sub-clause/heading
    boundaries directly from the document's own numbering (never from PDF
    bookmarks), merges consecutive clauses up to MAX_CHUNK_SIZE without ever
    splitting a clause itself, and prepends a deterministic chapter/section
    breadcrumb to each chunk so it stays self-describing in isolation."""
    boundaries = _find_clause_boundaries(full_text)
    units = _build_atomic_units(full_text, boundaries)
    groups = _merge_units(units)

    chunks = []
    for group_text, char_start, char_end, heading in groups:
        body = group_text.strip()
        if not body:
            continue

        if len(body) <= BODY_BUDGET:
            pieces = [(body, char_start, char_end)]
        else:
            # One pathologically long clause on its own — true last resort.
            pieces = _split_fixed(body, char_start, BODY_BUDGET, CHUNK_OVERLAP)

        for piece_text, abs_start, abs_end in pieces:
            chunk_text = f"{heading}: {piece_text}" if heading else piece_text
            page_start, page_end = map_offsets_to_pages(abs_start, max(abs_end - 1, abs_start), offset_map)
            chunks.append((chunk_text, page_start, page_end))
    return chunks


def chunk_document(records_for_one_doc: list[PageRecorder], pdf_path: Path) -> list[Chunk]:
    """Chunks one document, preserving page provenance."""
    if not records_for_one_doc:
        return []

    # Insure the page order is stable before building the offset map
    pages = sorted(records_for_one_doc, key=lambda r: r.page_number)

    doc_id = pages[0].doc_id
    source_file = pdf_path.name

    full_text, offset_map = build_offset_map(pages)
    pieces = split_text(full_text, offset_map)

    chunks = []
    for index, (text, page_start, page_end) in enumerate(pieces):
        chunks.append(
            Chunk(
                chunk_id=(
                    f"{doc_id}:"
                    f"{hashlib.sha256(source_file.encode('utf-8')).hexdigest()[:8]}:"
                    f"{index:04d}"
                ),
                text=text,
                source_file=source_file,
                doc_id=doc_id,
                page_start=page_start,
                page_end=page_end,
            )
        )

    return chunks


def chunk_corpus(records: list[PageRecorder], folder: Path, cache_file: Path) -> list[Chunk]:
    """Chunk every ingested document and return a flat list of all chunks."""
    cached = load_cache(cache_file)
    if cached is not None and chunk_cache_is_valid(cached, folder):
        print("Loaded chunks from cache (structure_aware).")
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
    save_cache(chunks, cache_file)

    return chunks


"""
chunk_corpus(records, folder, cache_file)
├── group_by_document(records)
└── for each document:
    └── chunk_document(records_for_one_doc, pdf_path)
        ├── build_offset_map(pages)                    [joins page texts, keeps line breaks]
        └── split_text(full_text, offset_map)
            ├── _find_clause_boundaries(full_text)      [regex: heading/decimal/lettered/FAQ line starts]
            ├── _build_atomic_units(...)                [slice between boundaries, track breadcrumb]
            ├── _merge_units(...)                       [pack units up to MAX_CHUNK_SIZE, never split one]
            └── _split_fixed(...)                       [true last resort: one oversized unit]
├── validate_chunks(chunks)
└── save_cache(chunks, cache_file)   /  load_cache(cache_file) checked at the top of chunk_corpus
"""
