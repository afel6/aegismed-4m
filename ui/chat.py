"""The Ask tab: a chat with the clinical assistant, kept per clinic.

Asking takes one click: the Ask button or a question chip queues the question in a callback, which also clears
the composer, and the run that follows sends it. The pipeline's steps appear live under "How this answer was
made", one line per step updated in place, and the answer is then typed out on screen.
"""

import re
import time
from collections.abc import Iterator
from typing import Any

import streamlit as st

from src.core.constants import TENANT_NAMES, TENANT_PREFIX
from src.core.schemas import ClinicalQueryResponse, Mode, PipelineStepEvent, StepName, TenantID
from ui.answer import (
    ASSISTANT_AVATAR,
    STEP_ACTIVE,
    follow_ups,
    made_label,
    render_details,
    render_question,
    render_turn,
    step_line,
)
from ui.api_client import ApiError
from ui.common import (
    EMPTY_QUESTION_LINE,
    OS_ERROR_LINE,
    QUESTION_MAX_CHARS,
    build_client,
    check_tenant,
    save,
    saved,
    show_problem,
    without_images,
)

PENDING = "pending_question"
NO_ANSWER_LINE = "No answer came back from the gateway."
TYPING_SECONDS = 1.2  # the whole answer is on screen within this time, however long it is
WORD_PAUSE_S = 0.03
STARTERS: dict[TenantID, tuple[str, ...]] = {
    "Clinic_A": (
        "What is our first-hour sepsis bundle?",
        "When should discharge planning start to prevent readmission?",
        "How many admissions per month in 2026?",
    ),
    "Clinic_B": (
        "How do we titrate heart failure medicines?",
        "When must a high HbA1c be reported to the study physician?",
        "How many admissions per month in 2026?",
    ),
}


def render_ask_tab(tenant: TenantID, mode: Mode) -> None:
    turns: list[dict[str, Any]] = saved("qa", tenant) or []
    pending = take_pending(tenant)
    empty = pending is not None and not pending["question"]
    if empty:
        pending = None
    render_greeting(tenant)
    if not turns and pending is None:
        render_chips("starters", "starter", STARTERS[tenant])
    for index, turn in enumerate(turns):
        render_turn(tenant, turn, index)
    if pending is not None:
        turn = ask(tenant, mode, pending, turns)
        if turn is None:
            render_composer(tenant, empty)
            return
        turns = [*turns, turn]
    if turns:
        render_chips("follow_ups", "follow_up", follow_ups(turns[-1]), "Ask next")
    render_composer(tenant, empty)


def render_greeting(tenant: TenantID) -> None:
    with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
        st.markdown(
            f"Hello. I answer for **{TENANT_NAMES[tenant]}**, from its own records and shared medical "
            "literature, and I show my sources. Ask about a protocol, a patient or your clinic's numbers."
        )


def render_chips(group: str, prefix: str, questions: tuple[str, ...] | list[str], title: str = "") -> None:
    """Question chips: one click asks the chip's question."""
    if not questions:
        return
    if title:
        st.caption(title)
    with st.container(key=group, horizontal=True, gap="small"):
        for number, question in enumerate(questions):
            st.button(question, key=f"{prefix}_{number}", on_click=queue_question, args=(question,))


def render_composer(tenant: TenantID, empty: bool) -> None:
    """The question box, the clinic's patient field and Ask; a note above them when Ask found no question."""
    with st.container(key="composer", border=True):
        if empty:
            st.warning(EMPTY_QUESTION_LINE, icon=":material/edit:")
        patient_column, question_column = st.columns([1, 3])
        patient_column.text_input(
            "Patient (optional)",
            key=f"patient_id_{tenant}",
            placeholder=f"{TENANT_PREFIX[tenant]}-0001",
            help="A patient id of this clinic. Leave it empty for a general question.",
        )
        question_column.text_area(
            "Your question",
            key="question",
            max_chars=QUESTION_MAX_CHARS,
            height=96,
            placeholder="Ask about a protocol, a patient or your clinic's numbers",
        )
        st.button("Ask", key="ask", type="primary", icon=":material/send:", on_click=queue_question)


def queue_question(chip: str | None = None) -> None:
    """Callback of Ask and of every chip: queues the question for the clinic selected now, then clears the
    composer. The clinic is read here, not bound when the button was drawn: a clinic switch and a click can
    arrive in the same run."""
    tenant = st.session_state["tenant"]
    question = st.session_state.get("question", "") if chip is None else chip
    patient_id = st.session_state.get(f"patient_id_{tenant}", "").strip() or None
    st.session_state[PENDING] = {"tenant": tenant, "question": question.strip(), "patient_id": patient_id}
    if chip is None:
        st.session_state["question"] = ""


def take_pending(tenant: TenantID) -> dict[str, Any] | None:
    """The question queued for this clinic, once: it is removed from the session whatever happens to it."""
    pending = st.session_state.pop(PENDING, None)
    if pending is None or pending["tenant"] != tenant:
        return None
    return pending


def ask(
    tenant: TenantID, mode: Mode, pending: dict[str, Any], turns: list[dict[str, Any]]
) -> dict[str, Any] | None:
    """Sends the question and draws the new turn live; returns it, or None when it was not answered. The turn
    is saved before the answer is typed out, so a click during typing does not lose it. A question that was
    not answered goes back into the composer, so it can be sent again."""
    render_question(pending["question"])
    with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
        try:
            events, response = stream_steps(tenant, mode, pending)
        except ApiError as error:
            show_problem(tenant, error)
            st.session_state["question"] = pending["question"]
            return None
        turn = {**pending, "events": events, "response": response}
        save("qa", tenant, [*turns, turn])
        st.write_stream(typed(without_images(response.answer)))
        render_details(tenant, response, len(turns))
    return turn


def stream_steps(
    tenant: TenantID, mode: Mode, pending: dict[str, Any]
) -> tuple[list[PipelineStepEvent], ClinicalQueryResponse]:
    """Shows each step as it arrives, one line per step, then folds the lines away under the label. A request
    refused before its first step leaves no empty panel behind."""
    holder = st.empty()
    status = holder.status("Checking the clinic…", expanded=True)
    latest: dict[StepName, PipelineStepEvent] = {}
    try:
        response = read_stream(status, latest, tenant, mode, pending)
    except ApiError:
        if latest:
            status.update(label="The question was not answered", state="error", expanded=False)
        else:
            holder.empty()
        raise
    events = list(latest.values())
    status.update(label=made_label(events), state="complete", expanded=False)
    return events, response


def read_stream(
    status: Any,
    latest: dict[StepName, PipelineStepEvent],
    tenant: TenantID,
    mode: Mode,
    pending: dict[str, Any],
) -> ClinicalQueryResponse:
    """Draws each step's line as its events arrive and keeps the last event of each step in `latest`, in the
    order the steps began; returns the answer. Every item is checked to hold only this clinic's data before
    it is shown."""
    slots: dict[StepName, Any] = {}
    response = None
    try:
        for item in build_client(tenant, mode).query(pending["question"], patient_id=pending["patient_id"]):
            check_tenant(tenant, item)
            if isinstance(item, ClinicalQueryResponse):
                response = item
                continue
            if item.step not in slots:
                slots[item.step] = status.empty()
            slots[item.step].markdown(step_line(item))
            latest[item.step] = item
            if item.status == "started":
                status.update(label=f"{STEP_ACTIVE[item.step]}…")
    except OSError as error:
        raise ApiError(OS_ERROR_LINE) from error
    if response is None:
        raise ApiError(NO_ANSWER_LINE)
    return response


def typed(text: str) -> Iterator[str]:
    """The answer a word at a time, its spaces and line breaks kept, paced to finish within TYPING_SECONDS."""
    pieces = re.findall(r"\S+\s*|\s+", text)
    pause = min(WORD_PAUSE_S, TYPING_SECONDS / max(len(pieces), 1))
    for piece in pieces:
        yield piece
        time.sleep(pause)
