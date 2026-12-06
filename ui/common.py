"""What every panel of the UI shares: the gateway client, each clinic's saved results, the check that a reply
holds only the selected clinic's data, and the friendly lines shown when a request fails.

Each panel keeps its results per clinic in the session state and shows only the selected clinic's, so
switching the clinic never leaves the other clinic's data on the page.
"""

import os
from collections.abc import Callable
from typing import Any

import streamlit as st

from src.core.constants import SHARED, TENANT_NAMES
from src.core.schemas import ClinicalQueryResponse, Mode, SQLChartResponse, TenantID
from ui.api_client import ApiClient, ApiError

DEFAULT_API_URL = "http://127.0.0.1:8000"
MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # the gateway's limit, docs/contracts/api.md
QUESTION_MAX_CHARS = 2000  # the gateway's limit, docs/contracts/api.md
STATUS_LOCKED = 403  # the gateway's answer to a request that names another clinic's patient
STATUS_BUSY = 503  # the gateway's answer when the language model is unavailable
OTHER_CLINIC_LINE = "The reply held data of another clinic, so it is not shown."
OS_ERROR_LINE = "AegisMed could not finish this request on this computer. Try again."
EMPTY_QUESTION_LINE = "Type a question first."
MS_PER_SECOND = 1000


def duration(milliseconds: float) -> str:
    if milliseconds < MS_PER_SECOND:
        return f"{milliseconds:.0f} ms"
    return f"{milliseconds / MS_PER_SECOND:.1f} s"


def gateway_url() -> str:
    return os.environ.get("API_URL", DEFAULT_API_URL)


def build_client(tenant: TenantID, mode: Mode) -> ApiClient:
    """A client for the clinic and mode selected now. The tests put a fake factory in the session state."""
    factory = st.session_state.get("api_client_factory", ApiClient)
    return factory(gateway_url(), tenant, mode)


def saved(panel: str, tenant: TenantID) -> Any:
    """The panel's saved result for this clinic, or None."""
    return st.session_state.setdefault("results", {}).get((panel, tenant))


def save(panel: str, tenant: TenantID, result: Any) -> None:
    st.session_state.setdefault("results", {})[(panel, tenant)] = result


def clinics_in(reply: Any) -> set[str]:
    """Every clinic whose data a reply holds: the tenant_id of the reply and of an answer's steps, risk card
    and SQL result; the scope of its sources and facts (the shared corpus aside); the tenant_id column of
    SQL rows."""
    parts = [reply]
    scopes: list[str] = []
    if isinstance(reply, ClinicalQueryResponse):
        parts += [*reply.events, *(part for part in (reply.prognosis, reply.sql) if part is not None)]
        scopes += [passage.tenant_id for passage in reply.citations]
        scopes += [triple.tenant_scope for triple in reply.triples_used]
    rows = [row for part in parts if isinstance(part, SQLChartResponse) for row in part.rows]
    scopes += [str(row["tenant_id"]) for row in rows if "tenant_id" in row]
    return {part.tenant_id for part in parts} | (set(scopes) - {SHARED})


def check_tenant(tenant: TenantID, reply: Any) -> None:
    """Refuses a reply that holds another clinic's data, so it is never shown under this clinic's name."""
    if clinics_in(reply) != {tenant}:
        raise ApiError(OTHER_CLINIC_LINE)


def fetch[Reply](tenant: TenantID, request: Callable[[], Reply]) -> Reply:
    """Runs one gateway call for the clinic and returns its reply once it holds only this clinic's data. An
    error of this computer (a file or a socket) becomes an ApiError with one friendly line."""
    try:
        reply = request()
    except OSError as error:
        raise ApiError(OS_ERROR_LINE) from error
    check_tenant(tenant, reply)
    return reply


def without_images(text: str) -> str:
    """The text with every "![" escaped. Each markdown image starts with "![", inline or reference-style, so
    none is drawn: the browser would load the image's URL, and the URL could carry data out of the page. The
    text still reads the same. Every text the gateway sends goes through here before Streamlit renders it as
    markdown, labels and alerts included."""
    return text.replace("![", "!\\[")


def show_problem(tenant: TenantID, error: ApiError) -> None:
    """One friendly line for a failed request: a lock for another clinic's patient, a pause for a model that
    is unavailable, the gateway's own line otherwise."""
    if error.status_code == STATUS_LOCKED:
        name = TENANT_NAMES[tenant]
        st.warning(
            f"**Locked for {name}.** This request names a patient of another clinic, so nothing was shown. "
            "Switch the clinic above to work with that patient.",
            icon=":material/lock:",
        )
    elif error.status_code == STATUS_BUSY:
        st.warning(f"{without_images(error.detail)} Try again in a moment.", icon=":material/hourglass_top:")
    else:
        st.error(without_images(error.detail), icon=":material/error:")
