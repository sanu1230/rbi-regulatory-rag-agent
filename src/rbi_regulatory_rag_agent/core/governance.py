# governance.py
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
import json

from rbi_regulatory_rag_agent.core.llm_provider import GeneratedAnswer
from rbi_regulatory_rag_agent.core.verifier import VerificationResult
from rbi_regulatory_rag_agent.core.privacy import redact_pii


@dataclass
class GovernanceRecord:
    timestamp: str
    query: str
    redacted_query: str
    answer: str
    is_grounded: bool
    source_chunk_ids: list[str]
    model_name: str


def build_record(query: str, answer: GeneratedAnswer, verification: VerificationResult) -> GovernanceRecord:
    """Builds the audit record for one query/answer interaction."""
    safe_query = redact_pii(query)
    return GovernanceRecord(
        timestamp=datetime.now(timezone.utc).isoformat(),
        query=safe_query,
        redacted_query=safe_query,
        answer=redact_pii(answer.answer),
        is_grounded=verification.is_grounded,
        source_chunk_ids=answer.source_chunk_ids,
        model_name=answer.model_name,
    )


def validate_record(record: GovernanceRecord) -> None:
    """Sanity-checks the governance record before it's logged."""
    if not record.query.strip():
        raise ValueError("Governance record has an empty query.")
    if not record.timestamp:
        raise ValueError("Governance record is missing a timestamp.")


def log_record(record: GovernanceRecord, log_path: Path) -> None:
    """Appends the record as one JSON line to the audit log."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(record)) + "\n")


def govern(query: str, answer: GeneratedAnswer, verification: VerificationResult, log_path: Path) -> GovernanceRecord:
    """Builds, validates, and logs the audit record for one interaction."""
    record = build_record(query, answer, verification)
    validate_record(record)
    log_record(record, log_path)
    return record
