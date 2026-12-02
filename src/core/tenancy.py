"""The tenant of a request: the exact header check and the patient-id check."""

import re
from typing import get_args
from uuid import uuid4

from src.core.constants import TENANT_PREFIX
from src.core.errors import CrossTenantAccessError, TenantError
from src.core.schemas import Mode, TenantContext, TenantID

# docs/contracts/api.md: a tenant prefix, a hyphen, four or more digits; group 1 is the character before.
_PATIENT_ID = re.compile(rf"(.?)({'|'.join(TENANT_PREFIX.values())})-[0-9]{{4,}}", re.DOTALL)


def tenant_context(header: str | None, mode: Mode) -> TenantContext:
    """The context of a request whose X-Tenant-ID header is exactly a tenant, with a trace id of its own."""
    if header not in get_args(TenantID):
        raise TenantError("X-Tenant-ID must be exactly Clinic_A or Clinic_B.")
    return TenantContext(tenant_id=header, trace_id=uuid4().hex, mode=mode)


def check_patient_ids(ctx: TenantContext, *texts: str) -> None:
    """Raises CrossTenantAccessError when a text holds a patient id of the other tenant."""
    own = TENANT_PREFIX[ctx.tenant_id]
    found = (pair for text in texts for pair in _PATIENT_ID.findall(text))
    # A letter before the prefix makes another word ("SUB-0001"); a digit does not ("A-0001B-0002").
    if any(prefix != own and not before.isalpha() for before, prefix in found):
        raise CrossTenantAccessError("The request names a patient of another clinic.")
