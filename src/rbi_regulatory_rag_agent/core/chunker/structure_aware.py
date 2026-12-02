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

# Bump whenever the splitting logic changes: cached chunks and the index are then rebuilt.
# 2 = natural-break fallback for over-long clauses + wrapped cross-reference guard.
CHUNKER_VERSION = "2"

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

# A cross-reference that word-wraps ("...as assigned to it in clause" / "(p) of sub-section (1)...",
# "...as provided in Rule" / "114H.") puts a clause-like number at a line start mid-sentence.
# If the previous line ends with a reference word, the number belongs to that sentence.
_XREF_TAIL_RE = re.compile(
    r"\b(?:clauses?|sub-clauses?|sections?|sub-sections?|paragraphs?|paras?|rules?|regulations?|items?|"
    r"chapters?|annex(?:ure)?s?)\s*$", re.IGNORECASE)


def _is_heading_line(line: str) -> bool:
    return bool(_HEADING_RE.match(line))


def _is_boundary_line(line: str, lookahead: str = "", previous: str = "") -> bool:
    if _TOC_SIGNAL_RE.search(line) or _TOC_SIGNAL_RE.search(lookahead):
        return False
    if previous and _XREF_TAIL_RE.search(previous) and not _HEADING_RE.match(line):
        return False
    return any(pattern.match(line) for pattern in _BOUNDARY_PATTERNS)


# ---------------------------------------------------------------------------
# Fallback for ONE clause that is longer than the chunk budget on its own.
# Cut points, most preferred first (a cut never falls mid-sentence unless a single
# sentence is itself longer than the budget):
#   1. a line ending with "." ":" or ";"   (paragraph proxy: ingest keeps PDF line breaks, not blank lines)
#   2. a sentence end: ". " followed by a capital letter, "(" or a quote, not after an abbreviation
#   3. a semicolon inside a line (long provisos are often semicolon lists)
#   4. a space (last resort, for one sentence longer than the budget)
# Each continuation piece starts with the previous piece's last full sentence (if short) and is
# labelled with the clause number, e.g. "5.12 (continued): ...".
# ---------------------------------------------------------------------------
LABEL_RESERVE = 40                    # room for "5.12 (continued): "
PIECE_BUDGET = BODY_BUDGET - LABEL_RESERVE
MIN_PIECE = int(PIECE_BUDGET * 0.4)   # never cut so early that a tiny piece is produced
SENTENCE_OVERLAP_MAX = 300            # carry the previous last sentence only if it is this short

_ABBREVIATIONS = {
    "rs", "no", "nos", "sr", "viz", "ie", "eg", "etc", "ltd", "co", "pvt", "dr", "mr", "ms", "mrs", "st", "vs",
    "art", "cl", "para", "paras", "sec", "secs", "fig", "govt", "dept", "ref", "approx", "max", "min", "rbi",
}
_LINE_END_RE = re.compile(r"[.;:][\"'”’)\]]*\n")
_SENTENCE_END_RE = re.compile(r"\.[\"'”’)\]]*\s+(?=[A-Z(\"“‘])")
_SEMICOLON_RE = re.compile(r";\s+")
_SPACE_RE = re.compile(r"\s+")


def _is_abbreviation(text: str, dot_pos: int) -> bool:
    """True if the '.' at dot_pos ends an abbreviation ("Rs.", "No.", "i.e.") or a single letter/number."""
    word = re.search(r"([A-Za-z.]+)$", text[max(0, dot_pos - 8):dot_pos])
    if not word:
        return text[dot_pos - 1:dot_pos].isdigit()       # "5." inside a sentence is a number, not an end
    token = word.group(1).replace(".", "").lower()
    return token in _ABBREVIATIONS or len(token) == 1


def _cut_points(text: str) -> list[list[int]]:
    """Candidate cut positions (index just after the break) for each priority level."""
    sentence = [m.end() for m in _SENTENCE_END_RE.finditer(text) if not _is_abbreviation(text, m.start())]
    return [
        [m.end() for m in _LINE_END_RE.finditer(text)],
        sentence,
        [m.end() for m in _SEMICOLON_RE.finditer(text)],
        [m.end() for m in _SPACE_RE.finditer(text)],
    ]


def _clause_label(text: str) -> str:
    """The clause's own number from its first line ("5.12", "(a)", "Query 4"), or '' if none."""
    first = text.lstrip().split("\n", 1)[0]
    for pattern in _BOUNDARY_PATTERNS:
        m = pattern.match(first)
        if m and not _HEADING_RE.match(first):
            return m.group(0).strip()
    return ""


def _split_oversized(text: str, base_offset: int) -> list[tuple[str, int, int]]:
    """Split ONE over-long clause at natural breaks. Returns (piece_text, abs_start, abs_end);
    positions are in the full document's offset space (base_offset = the clause's start)."""
    lead = len(text) - len(text.lstrip())
    end_all = len(text.rstrip())
    levels = _cut_points(text)
    sentence_starts = sorted(set(levels[0] + levels[1]))
    label = _clause_label(text)

    pieces, start = [], lead
    while start < end_all:
        if end_all - start <= PIECE_BUDGET:
            cut = end_all
        else:
            window_lo, window_hi = start + MIN_PIECE, start + PIECE_BUDGET
            cut = None
            for positions in levels:                       # highest-priority level with a cut in the window
                inside = [p for p in positions if window_lo <= p <= window_hi]
                if inside:
                    cut = inside[-1]
                    break
            if cut is None:                                # no whitespace at all: hard cut
                cut = window_hi
        piece = text[start:cut].strip()
        if piece:
            if pieces and label:
                piece = f"{label} (continued): {piece}"
            pieces.append((piece, base_offset + start, base_offset + cut))
        if cut >= end_all:
            break
        # Next piece starts at the last full sentence of this one, if short, so context carries over.
        prev = [p for p in sentence_starts if start < p < cut and cut - p <= SENTENCE_OVERLAP_MAX]
        start = prev[-1] if prev else cut
        while start < end_all and text[start].isspace():
            start += 1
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
        previous = stripped_lines[i - 1] if i else ""
        if _is_boundary_line(line, lookahead, previous):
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
            # One clause longer than the budget on its own: split it at natural breaks.
            pieces = _split_oversized(group_text, char_start)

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
    if cached is not None and chunk_cache_is_valid(cached, folder, cache_file, CHUNKER_VERSION):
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
    save_cache(chunks, cache_file, CHUNKER_VERSION)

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
            └── _split_oversized(...)                   [one clause over budget: cut at line end > sentence
                                                         end > semicolon > word; sentence overlap; "(continued)"]
├── validate_chunks(chunks)
└── save_cache(chunks, cache_file)   /  load_cache(cache_file) checked at the top of chunk_corpus
"""
