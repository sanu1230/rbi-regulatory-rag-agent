"""Small, shared PII redaction helpers for model requests and local logs."""
import re




PII_PATTERNS = {
    "account_number": re.compile(
        r"\b(?P<label>(?:(?:my|the)\s+)?(?:account\s*(?:number|no\.?|#)?|a/c)\s*(?:(?:is|:|#|-)\s*)?)(?P<value>\d{9,18})\b",
        re.IGNORECASE,
    ),
    "pan": re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b", re.IGNORECASE),
    "aadhaar": re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b"),
    "email": re.compile(r"\b[\w.+-]+@[\w.-]+\.\w+\b"),
}

def redact_pii(text: str) -> str:
    """Mask common Indian financial identifiers before transmission or logging."""
    redacted = text
    for label, pattern in PII_PATTERNS.items():
        if label == "account_number":
            redacted = pattern.sub(
                lambda match :(
                    f"{match.group('label')}[REDACTED_ACCOUNT_NUMBER]"
                ),
                redacted
            )
        else:
            redacted = pattern.sub(f"[REDACTED_{label.upper()}]", redacted)
    return redacted
