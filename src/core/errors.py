"""Errors the service raises on purpose. docs/contracts/api.md maps each one to an HTTP status."""


class AegisError(Exception):
    """Base class for every error in this package."""


class TenantError(AegisError):
    """The tenant is missing or is not exactly Clinic_A or Clinic_B (HTTP 400)."""


class CrossTenantAccessError(AegisError):
    """The request names a resource of the other tenant (HTTP 403)."""


class UnsafeSQLError(AegisError):
    """The SQL guard refused a statement (HTTP 422)."""


class VisionParseError(AegisError):
    """A lab-report image could not be read into a valid LabExtractionResult (HTTP 422)."""


class LLMUnavailableError(AegisError):
    """The language model could not be reached or gave no reply (HTTP 503)."""
