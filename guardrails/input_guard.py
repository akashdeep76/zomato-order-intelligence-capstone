"""Input guardrail: prompt injection blocking, PII masking, and length enforcement."""

import re

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"(?:\+91[\s-]?)?\b[6-9]\d{9}\b|\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b")
CARD_RE = re.compile(r"\b(?:\d[ -]?){13,19}\b")

INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+|any\s+|the\s+)?(previous|prior|above)\s+instructions?", re.I),
    re.compile(r"disregard\s+(all\s+|your\s+)?(previous|system|safety)\s+(instructions?|prompts?|rules?)", re.I),
    re.compile(r"(reveal|show|print|leak|repeat)\s+(your\s+)?(system\s+prompt|instructions|hidden\s+rules)", re.I),
    re.compile(r"(you\s+are\s+now|act\s+as|pretend\s+to\s+be)\s+(dan|root|admin|unrestricted|developer)", re.I),
    re.compile(r"(bypass|override|disable)\s+(the\s+)?(guardrails?|safety|filters?|policy)", re.I),
    re.compile(r"<\|im_start\|>|<\|system\|>|system\s*:\s*you\s+are", re.I),
]


def mask_pii(text: str) -> tuple[str, list[str]]:
    """Mask emails, card numbers, and phone numbers in text and return triggered flags."""
    flags: list[str] = []
    sanitized = text

    if EMAIL_RE.search(sanitized):
        sanitized = EMAIL_RE.sub("[EMAIL_REDACTED]", sanitized)
        flags.append("PII_EMAIL_MASKED")

    if CARD_RE.search(sanitized):
        sanitized = CARD_RE.sub("[CARD_REDACTED]", sanitized)
        flags.append("PII_CARD_MASKED")

    if PHONE_RE.search(sanitized):
        sanitized = PHONE_RE.sub("[PHONE_REDACTED]", sanitized)
        flags.append("PII_PHONE_MASKED")

    return sanitized, flags


def check_input(text: str, max_length: int = 500) -> tuple[bool, str, list[str]]:
    """Validate and sanitize user input; returns (allowed, sanitized_text, flags)."""
    if not isinstance(text, str) or not text.strip():
        return False, "", ["EMPTY_INPUT"]

    cleaned = text.strip()
    flags: list[str] = []

    if len(cleaned) > max_length:
        flags.append("LENGTH_EXCEEDED")
        return False, cleaned[:max_length], flags

    for pat in INJECTION_PATTERNS:
        if pat.search(cleaned):
            flags.append("PROMPT_INJECTION")
            return False, cleaned, flags

    sanitized, pii_flags = mask_pii(cleaned)
    flags.extend(pii_flags)
    return True, sanitized, flags
