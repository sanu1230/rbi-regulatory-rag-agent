import pytest
from rbi_regulatory_rag_agent.core.privacy import redact_pii


@pytest.mark.parametrize("text, expected", [
    ("My account 123456789012 was charged", "My account [REDACTED_ACCOUNT_NUMBER] was charged"),
    ("account number is 9876543210", "account number is [REDACTED_ACCOUNT_NUMBER]"),
    ("A/c: 123456789", "A/c: [REDACTED_ACCOUNT_NUMBER]"),
    ("PAN ABCDE1234F", "PAN [REDACTED_PAN]"),
    ("Aadhaar 1234 5678 9012", "Aadhaar [REDACTED_AADHAAR]"),
    ("mail me at test@example.com", "mail me at [REDACTED_EMAIL]"),
])
def test_pii_is_redacted(text, expected):
    assert redact_pii(text) == expected


@pytest.mark.parametrize("text", [
    "Section 45-IA of the RBI Act, 1934",
    "Net owned fund of Rs 2,00,00,000",
    "Master Direction DOR.CRE.REC.66/21.07.001/2022-23",
    "Paragraph 3.1.2 applies from April 1, 2025",
])
def test_regulatory_text_is_untouched(text):
    assert redact_pii(text) == text