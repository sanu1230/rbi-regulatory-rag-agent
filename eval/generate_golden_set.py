# eval/generate_golden_set.py
"""Builds a second, bigger golden eval set: 5 LLM-generated questions per PDF,
saved separately as golden_qa_full.xlsx.
The original golden_qa.xlsx (10 docs, 50 questions) is left untouched.

For each document, sends its full page-marked text to Gemini and asks for 5
JSON question/answer/page rows. This is auto-generated ground truth -- spot
check a sample against the source PDFs before trusting it fully.

Run: python eval/generate_golden_set.py
"""
import json
import sys
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from google import genai

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from rbi_regulatory_rag_agent.config import DATA_FOLDER, CACHE_PATH, LLM_MODEL_NAME
from rbi_regulatory_rag_agent.core.ingest import ingest_corpus, PageRecorder
from rbi_regulatory_rag_agent.core.chunker.common import group_by_document

load_dotenv()

QUESTIONS_PER_DOC = 5
OUTPUT_PATH = Path(__file__).resolve().parent / "golden_qa_full.xlsx"

PROMPT_TEMPLATE = """Below is the full text of an RBI regulatory document, split into pages \
marked "--- PAGE n ---".

Write exactly {n} question-answer pairs for testing a document-retrieval system. Rules:
1. Each question must be answerable from a SINGLE page's content alone (no \
synthesis across pages).
2. Prefer concrete, factual questions: numbers, thresholds, timelines, \
definitions, specific procedures/obligations -- not vague "what does this \
document cover" questions.
3. Spread the 5 questions across different pages/sections of the document, \
not all from the first page.
4. For each question, give the exact page number where the answer appears, \
and a concise 1-2 sentence answer grounded only in that page's text.
5. Output ONLY a JSON array of {n} objects, nothing else, no markdown fences:
[{{"page": <int>, "question": "...", "answer": "..."}}, ...]

Document text:
{document_text}
"""


def build_page_marked_text(pages: list[PageRecorder]) -> str:
    pages = sorted(pages, key=lambda r: r.page_number)
    return "\n".join(f"--- PAGE {p.page_number} ---\n{p.text}" for p in pages)


def parse_json_array(raw: str) -> list[dict]:
    """Extracts just the first top-level [...] array by bracket-depth matching,
    ignoring any markdown fences or trailing commentary the model adds around it."""
    start = raw.find("[")
    if start == -1:
        raise ValueError(f"No JSON array found in response: {raw[:200]!r}")

    depth = 0
    for i in range(start, len(raw)):
        if raw[i] == "[":
            depth += 1
        elif raw[i] == "]":
            depth -= 1
            if depth == 0:
                return json.loads(raw[start:i + 1])

    raise ValueError(f"Unterminated JSON array in response: {raw[:200]!r}")


def generate_questions_for_doc(client: genai.Client, source_file: str, pages: list[PageRecorder]) -> list[dict]:
    document_text = build_page_marked_text(pages)
    prompt = PROMPT_TEMPLATE.format(n=QUESTIONS_PER_DOC, document_text=document_text)

    response = client.models.generate_content(
        model=LLM_MODEL_NAME,
        contents=prompt,
        config={"max_output_tokens": 2048, "response_mime_type": "application/json"},
    )
    raw = (response.text or "").strip()

    rows = parse_json_array(raw)
    valid_pages = {p.page_number for p in pages}
    for row in rows:
        if row["page"] not in valid_pages:
            raise ValueError(f"{source_file}: generated page {row['page']} is not in this document")
    return rows


def main():
    records = ingest_corpus(DATA_FOLDER, CACHE_PATH)
    grouped = group_by_document(records)
    client = genai.Client()

    if OUTPUT_PATH.exists():
        existing_df = pd.read_excel(OUTPUT_PATH)
        all_rows = existing_df.to_dict("records")
        done_docs = set(existing_df["document"])
        next_id = int(existing_df["id"].max()) + 1
        print(f"Resuming: {len(done_docs)} documents already done, skipping them.")
    else:
        all_rows = []
        done_docs = set()
        next_id = 1

    for doc_num, (_document_key, pages) in enumerate(grouped.items(), start=1):
        source_file = pages[0].source_file
        if source_file in done_docs:
            continue

        print(f"[{doc_num}/{len(grouped)}] Generating for {source_file} ({len(pages)} pages)...")
        try:
            rows = generate_questions_for_doc(client, source_file, pages)
        except Exception as e:
            print(f"  FAILED on {source_file}: {e}")
            continue

        for row in rows:
            all_rows.append({
                "id": next_id,
                "document": source_file,
                "page": row["page"],
                "question": row["question"],
                "answer": row["answer"],
            })
            next_id += 1
        time.sleep(0.5)

    df = pd.DataFrame(all_rows, columns=["id", "document", "page", "question", "answer"])
    df.to_excel(OUTPUT_PATH, index=False)
    print(f"\nSaved {len(df)} questions across {df['document'].nunique()} documents to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
