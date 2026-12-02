"""One call of the redactor, with the samples its tests share."""

from src.core.pii import Redactor
from src.core.testing import make_ctx

VALID_ID = "10000000146"
PHONE = "+90 532 123 45 67"
CLOUD = make_ctx("Clinic_A", "CLOUD_NIM")


def redact(text, names=(), ctx=CLOUD):
    return Redactor(lambda _: names).redact(ctx, text)
