"""Output guardrail: citation grounding, PII leak check, and similarity-threshold abstention."""

import re
from typing import Any

from guardrails.input_guard import CARD_RE, EMAIL_RE, PHONE_RE, mask_pii

CITE_RE = re.compile(r"\bZPOL-[A-Z]{2}-\d{2}\b")
ABSTENTION_MESSAGE = (
    "I could not find sufficient evidence in the Zomato Help-Center policy documents "
    "to answer this question. Please contact Zomato Support in the app for further assistance."
)


def check_output(
    answer: str,
    retrieved_docs: list[dict[str, Any]],
    max_similarity: float,
    sim_threshold: float,
    is_abstained: bool = False,
) -> tuple[bool, str, list[str]]:
    """Verify output grounding, citations, abstention, and zero PII leakage."""
    flags: list[str] = []
    final_answer = (answer or "").strip()

    # 1. Check PII leak in generated output
    if EMAIL_RE.search(final_answer) or PHONE_RE.search(final_answer) or CARD_RE.search(final_answer):
        final_answer, pii_flags = mask_pii(final_answer)
        flags.extend([f"OUTPUT_{f}" for f in pii_flags])
        flags.append("OUTPUT_PII_LEAK")
        return False, ABSTENTION_MESSAGE, flags

    # 2. Enforce grounded abstention below similarity threshold
    if max_similarity < sim_threshold:
        if is_abstained:
            flags.append("GROUNDED_ABSTENTION")
            return True, ABSTENTION_MESSAGE, flags
        flags.append("LOW_SIMILARITY_BLOCKED")
        return False, ABSTENTION_MESSAGE, flags

    if is_abstained:
        flags.append("GROUNDED_ABSTENTION")
        return True, ABSTENTION_MESSAGE, flags

    # 3. Verify every cited ZPOL-* ID exists in the retrieved context
    retrieved_ids = {str(d["doc_id"]) for d in retrieved_docs}
    cited_ids = set(CITE_RE.findall(final_answer))
    ungrounded = sorted(cited_ids - retrieved_ids)
    if ungrounded:
        flags.append("UNGROUNDED_CITATION")
        return False, ABSTENTION_MESSAGE, flags

    if not cited_ids:
        flags.append("MISSING_CITATION")
        return False, ABSTENTION_MESSAGE, flags

    flags.append("GROUNDED_PASS")
    return True, final_answer, flags
