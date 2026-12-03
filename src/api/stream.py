"""A run of the pipeline as Server-Sent Events."""

import logging
from collections.abc import AsyncIterator, Callable, Iterable, Iterator
from itertools import chain

from anyio import CancelScope
from sse_starlette import EventSourceResponse
from starlette.concurrency import iterate_in_threadpool, run_in_threadpool

from src.core.schemas import ClinicalQueryResponse, PipelineStepEvent

Item = PipelineStepEvent | ClinicalQueryResponse

# At DEBUG the library logs every event, answers and rows included.
logging.getLogger("sse_starlette").setLevel(logging.INFO)

# JSON allows these characters as they are, but some clients take them for the end of a line.
_LINE_ENDS = {0x85: "\\u0085", 0x2028: "\\u2028", 0x2029: "\\u2029"}


def event_stream(steps: Iterator[Item]) -> EventSourceResponse:
    """The reply that sends each step as it happens. An error before the first step is raised here, so it can
    still be answered with a status."""
    first = next(steps)
    events = _events(chain([first], steps), steps.close)
    return EventSourceResponse(events, headers={"content-type": "text/event-stream"})


async def _events(items: Iterable[Item], close: Callable[[], None]) -> AsyncIterator[dict[str, str]]:
    """Every item as an event. A client that goes away ends the run after the step it is in; that wait is
    spent on a thread, so other requests are answered meanwhile."""
    try:
        async for item in iterate_in_threadpool(items):
            name = "result" if isinstance(item, ClinicalQueryResponse) else "step"
            yield {"event": name, "data": item.model_dump_json().translate(_LINE_ENDS)}
    finally:
        with CancelScope(shield=True):
            await run_in_threadpool(close)
