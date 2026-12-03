"""The output guardrail: what is checked and replaced in the model's answer before it leaves the service."""

import re
from collections.abc import Callable

from src.core.constants import TENANT_PREFIX
from src.core.errors import CrossTenantAccessError
from src.core.schemas import TenantContext
from src.core.tenancy import check_patient_ids
from src.pipeline.prompt import SYSTEM_PROMPT

_KEY_PREFIX = "nvapi-"

# What no answer for Clinic_A may hold: also right after a letter, and in the digits of any script. The same
# rule would take the id of a document ("PMQA-21645374") for a patient of Clinic_A.
_CLINIC_B_ID = re.compile(rf"{TENANT_PREFIX['Clinic_B']}-\d{{4}}")


def released(ctx: TenantContext, reply: str, redact: Callable[[str], str]) -> str | None:
    """The reply with its personal data redacted, or None when it must be withheld.

    It is withheld when it holds a patient id of the other clinic, a sentence of the system prompt or a key,
    in the model's words or once they are redacted.
    """
    text = reply.encode("utf-8", "replace").decode("utf-8")  # half a surrogate pair cannot be sent
    answer = redact(text)
    return None if any(_leaks(ctx, version) for version in (text, answer)) else answer


def _leaks(ctx: TenantContext, text: str) -> bool:
    if ctx.tenant_id == "Clinic_A" and _CLINIC_B_ID.search(text):
        return True
    try:
        check_patient_ids(ctx, text)
    except CrossTenantAccessError:
        return True
    words = _normal(text)
    return _KEY_PREFIX in words or any(sentence in words for sentence in _PROMPT_SENTENCES)


def _normal(text: str) -> str:
    return " ".join(text.split()).casefold()


_PROMPT_SENTENCES = [
    _normal(sentence).rstrip(".!?") for sentence in re.split(r"(?<=[.!?])\s+", SYSTEM_PROMPT)
]
