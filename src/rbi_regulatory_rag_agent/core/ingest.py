import pymupdf
from pathlib import Path
import dataclasses
from dataclasses import dataclass
import logging
import os
import hashlib
import unicodedata
import json

@dataclass
class PageRecorder:
    text: str
    source_file: str
    source_modified_time: float
    page_number: int
    doc_id: str

def clean_text(raw: str) -> str:
    """
    Cleans extracted page text: unicode normalization, de-hyphenation,
    then whitespace collapse. Header/footer/page-number stripping still
    TODO once we see which exact strings repeat in this corpus.

    Line breaks are preserved (only intra-line whitespace is collapsed):
    a clause's defining number (e.g. "5.12", "(a)") is reliably rendered at
    the start of a line in the source PDF, while an inline reference to that
    same number elsewhere in a sentence is not — collapsing newlines away
    would destroy the one signal that lets a downstream line-start regex
    tell "this clause begins here" apart from "this text merely cites it".
    """
    # Normalize unicode (curly quotes, non-breaking spaces, etc.) first
    cleaned = unicodedata.normalize("NFKC", raw)
    # Rejoin hyphenated line-wrap words BEFORE collapsing newlines away
    cleaned = cleaned.replace("-\n", "")
    # Collapse whitespace within each line, keep line breaks between lines
    lines = [" ".join(line.split()) for line in cleaned.splitlines()]
    cleaned = "\n".join(line for line in lines if line)
    return cleaned


def extract_page_text(pdf_path: Path) -> list[PageRecorder]:
    """Extracts text from each page of a PDF and returns a list of PageRecorder objects."""
    records = []
    source_modified_time = os.path.getmtime(pdf_path)
    doc_id = hashlib.md5(pdf_path.read_bytes()).hexdigest()
    with pymupdf.open(pdf_path) as doc:
        for page_number, page in enumerate(doc, start=1):
            text = clean_text(page.get_text())
            records.append(PageRecorder(text, pdf_path.name, source_modified_time, page_number, doc_id))
    return records


def extract_corpus(folder: Path) -> list[PageRecorder]:
    """Runs extract_page_text over every PDF in folder and flattens the results."""
    records = []
    for pdf_path in sorted(folder.glob("*.pdf")):
        records.extend(extract_page_text(pdf_path))
    return records


def validate_corpus(records: list[PageRecorder]) -> None:
    """Validates that all records have the same doc_id for each source file.
    and check if there is any mojibake in the text, empty pages."""
    issues = 0
    doc_id_map = {}
    for record in records:
        if record.source_file not in doc_id_map:
            doc_id_map[record.source_file] = record.doc_id
        elif doc_id_map[record.source_file] != record.doc_id:
            logging.warning(f"Doc ID mismatch for {record.source_file}: {doc_id_map[record.source_file]} vs {record.doc_id}")
            issues += 1

        if "\ufffd" in record.text:
            logging.warning(f"Mojibake found in {record.source_file} page {record.page_number}")
            issues += 1

        if not record.text.strip():
            logging.warning(f"Empty page found in {record.source_file} page {record.page_number}")
            issues += 1

    if issues == 0:
        print("Validated corpus with no issues.")
    else:
        print(f"Validated corpus with {issues} issues found.")


def validate_records(records: list[PageRecorder]) -> None:
    """Validates record fields as per PageRecorder."""
    issues = 0
    for record in records:
        if not isinstance(record.text, str):
            logging.warning(f"text is not a str in {record.source_file} page {record.page_number}")
            issues += 1
        if not isinstance(record.source_file, str):
            logging.warning(f"source_file is not a str in {record.source_file} page {record.page_number}")
            issues += 1
        if not isinstance(record.source_modified_time, float):
            logging.warning(f"source_modified_time is not a float in {record.source_file} page {record.page_number}")
            issues += 1
        if not isinstance(record.page_number, int):
            logging.warning(f"page_number is not an int in {record.source_file} page {record.page_number}")
            issues += 1
        if not isinstance(record.doc_id, str):
            logging.warning(f"doc_id is not a str in {record.source_file} page {record.page_number}")
            issues += 1

    if issues == 0:
        print("Validated record fields with no issues.")
    else:
        print(f"Validated record fields with {issues} issues found.")


def save_cache(records: list[PageRecorder], cache_file: Path) -> None:
    """Saves the list of PageRecorder objects to a JSON file."""
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    temp_file = cache_file.with_suffix(cache_file.suffix + ".tmp")
    with temp_file.open("w", encoding="utf-8") as f:
        json.dump([dataclasses.asdict(r) for r in records], f)
    temp_file.replace(cache_file)


def load_cache(cache_file: Path) -> list[PageRecorder] | None:
    """Loads cached PageRecorder objects, or None if no cache exists yet."""
    if not cache_file.exists():
        return None
    try:
        with cache_file.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        logging.warning("Ignoring unreadable ingest cache %s: %s", cache_file, exc)
        return None
    return [PageRecorder(**d) for d in data]


def cache_is_valid(cached: list[PageRecorder], folder: Path) -> bool:
    """True when cached file names and content hashes match the PDF folder."""
    cached_files = {(r.source_file, r.doc_id) for r in cached}
    current_files = {
        (pdf_path.name, hashlib.md5(pdf_path.read_bytes()).hexdigest())
        for pdf_path in folder.glob("*.pdf")
    }
    return bool(current_files) and cached_files == current_files


def ingest_corpus(folder: Path, cache_file: Path) -> list[PageRecorder]:
    """Extracts and validates the corpus, reusing the cache when nothing changed."""
    cached = load_cache(cache_file)
    if cached is not None and cache_is_valid(cached, folder):
        print("Loaded corpus from cache.")
        return cached

    records = extract_corpus(folder)
    validate_corpus(records)
    validate_records(records)
    save_cache(records, cache_file)
    return records

  


"""
ingest_corpus(folder, cache_file)
├── load_cache(cache_file)
├── cache_is_valid(cached, folder)        [source filenames and content hashes match]
│   └── cache hit → return cached          [prints "Loaded corpus from cache."]
└── cache miss →
    ├── extract_corpus(folder)
    │   └── for each pdf in sorted(folder.glob("*.pdf")):
    │       └── extract_page_text(pdf_path)
    │           ├── doc_id = md5(pdf bytes)
    │           ├── source_modified_time = os.path.getmtime(pdf_path)
    │           └── for each page: clean_text(page.get_text()) → PageRecorder
    │               [clean_text: NFKC normalize → de-hyphenate line-wraps → collapse whitespace]
    ├── validate_corpus(records)          [doc_id consistency per file, mojibake check, empty-page check]
    ├── validate_records(records)         [field type checks]
    ├── save_cache(records, cache_file)
    └── return records

"""
