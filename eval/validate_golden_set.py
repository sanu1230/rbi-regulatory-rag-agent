"""Validate the structure and source references in an RBI golden Q&A workbook.

This does not decide whether an answer is legally or factually correct. A
person must still compare every question and reference answer with its PDF.

Run from the project root:
    python .\eval\validate_golden_set.py
    python .\eval\validate_golden_set.py --file .\eval\golden_qa_full.xlsx
"""
import argparse
from collections import Counter
from pathlib import Path
import sys

import pandas as pd
import pymupdf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rbi_regulatory_rag_agent.config import DATA_FOLDER, EVAL_SET_PATH


REQUIRED_COLUMNS = ("question", "document", "page", "answer")
REVIEWED_VALUES = {"reviewed", "verified", "approved"}


def validate_workbook(workbook_path: Path) -> int:
    if not workbook_path.exists():
        raise FileNotFoundError(f"Evaluation workbook not found: {workbook_path}")

    frame = pd.read_excel(workbook_path)
    missing_columns = set(REQUIRED_COLUMNS) - set(frame.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing_columns))}")
    if frame.empty:
        raise ValueError("The evaluation workbook has no cases.")

    pdf_paths = {path.name: path for path in DATA_FOLDER.glob("*.pdf")}
    page_counts = {}
    errors = []
    warnings = []
    normalized_questions = Counter()
    seen_ids = set()

    for row_number, row in frame.iterrows():
        excel_row = row_number + 2
        question = "" if pd.isna(row["question"]) else str(row["question"]).strip()
        document = "" if pd.isna(row["document"]) else str(row["document"]).strip()
        answer = "" if pd.isna(row["answer"]) else str(row["answer"]).strip()

        if not question:
            errors.append(f"Row {excel_row}: question is blank.")
        else:
            normalized_questions[" ".join(question.casefold().split())] += 1
        if not document:
            errors.append(f"Row {excel_row}: document is blank.")
        elif document not in pdf_paths:
            errors.append(f"Row {excel_row}: source PDF is missing: {document}")
        if not answer:
            errors.append(f"Row {excel_row}: reference answer is blank.")

        try:
            page_number = float(row["page"])
            if not page_number.is_integer() or page_number < 1:
                raise ValueError
            page_number = int(page_number)
        except (TypeError, ValueError):
            errors.append(f"Row {excel_row}: page must be a positive integer.")
            continue

        if document in pdf_paths:
            if document not in page_counts:
                with pymupdf.open(pdf_paths[document]) as pdf:
                    page_counts[document] = len(pdf)
            if page_number > page_counts[document]:
                errors.append(
                    f"Row {excel_row}: page {page_number} exceeds {document}'s "
                    f"{page_counts[document]} pages."
                )

        if "id" in frame.columns and not pd.isna(row["id"]):
            case_id = str(row["id"]).strip()
            if case_id in seen_ids:
                errors.append(f"Row {excel_row}: duplicate case id {case_id!r}.")
            seen_ids.add(case_id)

    duplicates = [question for question, count in normalized_questions.items() if count > 1]
    for question in duplicates:
        warnings.append(f"Duplicate question ({normalized_questions[question]} rows): {question[:100]}")

    if "review_status" not in frame.columns:
        warnings.append(
            "No review_status column: the script cannot tell which reference answers "
            "a person has verified against the source PDFs."
        )
    else:
        statuses = frame["review_status"].fillna("").astype(str).str.strip().str.casefold()
        reviewed_count = int(statuses.isin(REVIEWED_VALUES).sum())
        warnings.append(f"Human-reviewed cases marked: {reviewed_count}/{len(frame)}.")

    print(f"Workbook: {workbook_path}")
    print(f"Cases: {len(frame)} | source PDFs referenced: {frame['document'].nunique()}")
    print(f"Structural errors: {len(errors)} | warnings: {len(warnings)}")
    for message in errors + warnings:
        print(f"- {message}")
    if not errors:
        print("Structural checks passed. Reference answers still need human verification.")
    return len(errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check golden Q&A workbook structure and PDF references.")
    parser.add_argument("--file", type=Path, default=EVAL_SET_PATH, help="Workbook to validate.")
    args = parser.parse_args()
    raise SystemExit(1 if validate_workbook(args.file) else 0)
