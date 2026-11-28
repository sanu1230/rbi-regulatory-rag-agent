"""Output guardrail: every citation in an answer must point at a passage that was actually retrieved.

Primary format: short source IDs. Every passage shown to the LLM carries an ID such as [S-3fa9c]
(RetrievedChunk.source_id); the LLM cites the ID, never a file name, so it cannot mangle long,
near-identical regulation titles. An ID is valid only if that passage was retrieved in this run.
Valid IDs are rewritten to [<file name> p.<start>-<end>] for the user.

Legacy format [<file> p.<a>-<b>] is still accepted; strict on *what* is cited, tolerant of *how*:
  - full-width brackets 【...】 are accepted like [...]
  - Unicode dashes (non-breaking hyphen, en/em dash) count as "-", commas and extra spaces are ignored,
    case is ignored
  - a page range inside a retrieved chunk's range counts (p.41-41 inside a chunk covering p.40-41)
Anything that still does not match a retrieved chunk is an invalid citation, and the answer is refused.
Valid tags are rewritten to the canonical form [<real file name> p.<start>-<end>] in normalized_answer.
"""
from dataclasses import dataclass, field
import re
import unicodedata

from rbi_regulatory_rag_agent.core.retriever import RetrievedChunk
from rbi_regulatory_rag_agent.core.llm_provider import GeneratedAnswer


@dataclass
class VerificationResult:
    query: str
    answer: str
    is_grounded: bool
    invalid_citations: list[str]
    citations: list[tuple[str, int, int]] = field(default_factory=list)  # valid, canonical file names
    normalized_answer: str = ""  # answer with valid tags rewritten to the canonical form


# What the user sees instead of an answer that failed the citation check (output guardrail).
REFUSAL_MESSAGE = (
    "I could not produce an answer backed by valid citations from the RBI corpus. "
    "Please rephrase the question or check the source documents directly."
)

_DASHES = "‐‑‒–—―−"
SOURCE_ID_PATTERN = re.compile(r"[\[【]\s*(S-[0-9a-f]{5}(?:\s*[,;]\s*S-[0-9a-f]{5})*)\s*[\]】]")
CITATION_PATTERN = re.compile(
    rf"[\[【]([^\[\]【】]+?)\s+p\.\s?(\d+)(?:\s?[-{_DASHES}]\s?(\d+))?[\]】]"
)


def _norm(name: str) -> str:
    name = unicodedata.normalize("NFKC", name)
    name = re.sub(f"[{_DASHES}]", "-", name).replace(",", "")
    return " ".join(name.split()).casefold()


def extract_citations(answer_text: str) -> list[tuple[str, int, int]]:
    """Extracts (source_file, page_start, page_end) tuples from citation tags in the answer, as typed."""
    return [(m[0], m[1], m[2]) for m in _matches(answer_text)]


def _matches(answer_text: str):
    for m in CITATION_PATTERN.finditer(answer_text):
        start = int(m.group(2))
        end = int(m.group(3)) if m.group(3) else start
        yield m.group(1).strip(), start, end, m


def _resolve(source_file: str, start: int, end: int, chunks: list[RetrievedChunk]) -> str | None:
    """Real file name of a retrieved chunk that covers the cited pages, or None."""
    key = _norm(source_file)
    for chunk in chunks:
        if _norm(chunk.source_file) == key and chunk.page_start <= start <= end <= chunk.page_end:
            return chunk.source_file
    return None


def verify_citations(answer: GeneratedAnswer, chunks: list[RetrievedChunk]) -> VerificationResult:
    """Checks every citation in the answer matches a chunk that was actually retrieved."""
    by_id = {c.source_id: c for c in chunks}
    invalid_citations: list[str] = []
    valid: list[tuple[str, int, int]] = []
    edits: list[tuple[int, int, str]] = []  # (start, end, replacement) for valid tags

    for m in SOURCE_ID_PATTERN.finditer(answer.answer):
        shown = []
        for sid in re.split(r"\s*[,;]\s*", m.group(1)):
            chunk = by_id.get(sid)
            if chunk is None:
                invalid_citations.append(f"[{sid}]")
                continue
            valid.append((chunk.source_file, chunk.page_start, chunk.page_end))
            shown.append(chunk.citation)
        if shown:
            edits.append((m.start(), m.end(), "".join(dict.fromkeys(shown))))

    for source_file, start, end, m in _matches(answer.answer):
        real_name = _resolve(source_file, start, end, chunks)
        if real_name is None:
            invalid_citations.append(f"[{source_file} p.{start}-{end}]")
            continue
        valid.append((real_name, start, end))
        edits.append((m.start(), m.end(), f"[{real_name} p.{start}-{end}]"))

    pieces, last = [], 0
    for start, end, replacement in sorted(edits):
        pieces.append(answer.answer[last:start] + replacement)
        last = end

    if not valid and not invalid_citations:
        invalid_citations.append("[MISSING_CITATION]")

    result = VerificationResult(
        query=answer.query,
        answer=answer.answer,
        is_grounded=len(invalid_citations) == 0,
        invalid_citations=invalid_citations,
        citations=list(dict.fromkeys(valid)),
        normalized_answer="".join(pieces) + answer.answer[last:],
    )

    validate_verification(result)
    return result


def validate_verification(result: VerificationResult) -> None:
    """Sanity-checks the verification result before returning it to the caller."""
    if not result.answer.strip():
        raise ValueError("Verification was run on an empty answer.")
    if result.is_grounded and result.invalid_citations:
        raise ValueError("is_grounded=True but invalid_citations is non-empty — inconsistent state.")
    if not result.is_grounded and not result.invalid_citations:
        raise ValueError("is_grounded=False but invalid_citations is empty — inconsistent state.")
