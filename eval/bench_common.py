"""What the benchmark scripts share: run metadata, JSON output, latency summaries, the cloud model client."""

import json
import statistics
import subprocess
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import NoReturn

from src.core.constants import TENANTS
from src.core.llm_router import LLMRouter
from src.core.pii import RedactingLLM, Redactor
from src.core.ports import LLMClient
from src.core.rows import patient_names
from src.core.schemas import TenantContext
from src.core.settings import Settings

CLOUD = "CLOUD_NIM"
_GIT_TIMEOUT_S = 30


class NotReadyError(ValueError):
    """The database or the cloud model the run needs is not ready; the message is one plain line."""


def stop_reason(error: BaseException) -> str:
    """What to tell the user about an error that ends a run: the line of a NotReadyError, else its kind."""
    return str(error) if isinstance(error, NotReadyError) else error_name(error)


def run_info() -> dict:
    """The commit of the run, whether tracked files differ from it, and the time of the run in UTC."""
    commit = _git("rev-parse", "HEAD")
    dirty = bool(_git("status", "--porcelain", "--untracked-files=no"))
    stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {"git_commit": commit, "git_dirty": dirty, "timestamp_utc": stamp}


def _git(*args: str) -> str:
    try:
        done = subprocess.run(
            ["git", *args], capture_output=True, text=True, check=True, timeout=_GIT_TIMEOUT_S
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        raise OSError("git could not report the commit of this run.") from error
    return done.stdout.strip()


def write_json(path: Path, data: object) -> None:
    """Writes data as indented JSON with a final newline; NaN or infinity raise ValueError."""
    text = json.dumps(data, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def summary_ms(values: Sequence[float]) -> dict:
    """Count, mean and median of the values; mean and median are None when there is none."""
    if not values:
        return {"n": 0, "mean": None, "median": None}
    return {"n": len(values), "mean": statistics.mean(values), "median": statistics.median(values)}


def error_name(error: BaseException) -> str:
    """The kind of the error and of its cause, never its message: a message can hold a URL or a key."""
    name = type(error).__name__
    cause = error.__cause__
    return f"{name} <- {type(cause).__name__}" if cause is not None else name


def cloud_llm(settings: Settings, *, vision: bool = True) -> LLMClient:
    """The cloud model behind the redactor, as the service runs it; NotReadyError when either is not ready."""
    router = LLMRouter(settings)
    names = partial(patient_names, settings.POSTGRES_URL)
    for tenant in TENANTS:
        try:
            names(TenantContext(tenant_id=tenant, trace_id="bench-preflight", mode=CLOUD))
        except Exception as error:  # the redactor needs the names; without them nothing may be sent
            raise NotReadyError(
                f"Patient names of {tenant} could not be read ({error_name(error)})."
            ) from None
    if not router.ready(CLOUD, vision=vision):
        raise NotReadyError("The cloud model is not ready: check NVIDIA_NIM_API_KEY and the model names.")
    return RedactingLLM(router, Redactor(names))


def fail(line: str) -> NoReturn:
    """Ends the program with one plain line on stderr."""
    print(line, file=sys.stderr)
    sys.exit(1)
