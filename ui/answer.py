"""One turn of the clinical chat as the doctor sees it: the steps that made the answer in plain words, the
answer, the readmission risk card, the sources, the knowledge-graph facts, the data behind the answer and the
questions to ask next.

A turn is a dict: question, patient_id, events (the last event of each step, in the order the steps began) and
response (the ClinicalQueryResponse).
"""

from typing import Any

import streamlit as st

from src.core.constants import SHARED, TENANT_NAMES
from src.core.schemas import ClinicalQueryResponse, Passage, PipelineStepEvent, StepName, TenantID, Triple
from ui.common import duration, without_images
from ui.insights import render_sql_result
from ui.theme import risk_card_html

ASSISTANT_AVATAR = ":material/health_and_safety:"
USER_AVATAR = ":material/stethoscope:"
EXCERPT_CHARS = 320
SOURCES_SHOWN = 2  # the rest fold away under "more sources"
FOLLOW_UP_QUESTION_CHARS = 80  # a longer question makes a chip too long to read at a glance

# What each step did, in the words of a colleague; the step's code follows in brackets.
STEP_DONE: dict[StepName, str] = {
    "TENANT_VERIFIED": "Confirmed the clinic and the patient",
    "VISION_OCR": "Read the lab report",
    "RDL_RISK": "Estimated the 30-day readmission risk",
    "ATLASKV": "Gathered medical knowledge-graph facts",
    "RAG": "Searched clinic protocols and shared literature",
    "SAFE_SQL": "Queried the clinic's records, read-only",
    "PII_GUARDRAIL": "Prepared the personal-data check",
    "ANSWER": "Wrote and checked the answer",
}
STEP_ACTIVE: dict[StepName, str] = {
    "TENANT_VERIFIED": "Checking the clinic",
    "VISION_OCR": "Reading the lab report",
    "RDL_RISK": "Estimating the readmission risk",
    "ATLASKV": "Gathering knowledge-graph facts",
    "RAG": "Searching protocols and literature",
    "SAFE_SQL": "Querying the clinic's records",
    "PII_GUARDRAIL": "Preparing the personal-data check",
    "ANSWER": "Writing the answer",
}
STATUS_MARK = {
    "started": ":gray[:material/pending:]",
    "done": ":green[:material/check_circle:]",
    "blocked": ":orange[:material/block:]",
    "error": ":red[:material/error:]",
}
STATUS_WORD = {"started": "in progress", "done": "", "blocked": "blocked", "error": "failed"}


def step_line(event: PipelineStepEvent) -> str:
    """One line of "How this answer was made": what the step did, its code, how it ended and how long it took,
    and the gateway's own note when there is one."""
    timing = duration(event.latency_ms) if event.status != "started" else ""
    facts = ", ".join(part for part in (STEP_DONE[event.step], STATUS_WORD[event.status], timing) if part)
    line = f"{STATUS_MARK[event.status]} {facts} `{event.step}`"
    return f"{line}  \n{without_images(event.detail)}" if event.detail else line


def made_label(events: list[PipelineStepEvent]) -> str:
    total = sum(event.latency_ms for event in events)
    steps = "step" if len(events) == 1 else "steps"
    return f"How this answer was made: {len(events)} {steps} in {duration(total)}"


def render_turn(tenant: TenantID, turn: dict[str, Any], index: int) -> None:
    """A saved turn: the doctor's question, then the answer with everything that came with it."""
    render_question(turn["question"])
    with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
        with st.expander(made_label(turn["events"]), icon=":material/route:"):
            for event in turn["events"]:
                st.markdown(step_line(event))
        st.markdown(without_images(turn["response"].answer))
        render_details(tenant, turn["response"], index)


def render_question(question: str) -> None:
    with st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(without_images(question))


def render_details(tenant: TenantID, response: ClinicalQueryResponse, index: int) -> None:
    """Everything that came with the answer, below it: the patient's risk and the clinic's numbers first, then
    the sources and facts, then the reminder to check the sources."""
    if response.prognosis is not None:
        st.html(risk_card_html(response.prognosis))
    if response.sql is not None:
        render_sql_result(response.sql)
    if response.citations:
        render_sources(response.citations, index)
    if response.triples_used:
        render_triples(response.triples_used)
    st.caption(
        f"Written by AegisMed from {TENANT_NAMES[tenant]}'s records and shared literature. "
        f"Check the sources before acting. Reference {without_images(response.trace_id)}."
    )


def render_sources(passages: list[Passage], index: int) -> None:
    """Source cards, the clinic's own documents first; past the first few they fold away."""
    ordered = sorted(passages, key=lambda passage: passage.tenant_id == SHARED)
    st.markdown(f"##### Sources ({len(passages)})", anchors=False)
    for number, passage in enumerate(ordered[:SOURCES_SHOWN]):
        render_source(passage, f"source_{index}_{number}")
    if len(ordered) > SOURCES_SHOWN:
        with st.expander(f"{len(ordered) - SOURCES_SHOWN} more sources", icon=":material/library_books:"):
            for number, passage in enumerate(ordered[SOURCES_SHOWN:], start=SOURCES_SHOWN):
                render_source(passage, f"source_{index}_{number}")


def render_source(passage: Passage, key: str) -> None:
    with st.container(border=True, key=key):
        scope = (
            ":gray-badge[Shared literature]" if passage.tenant_id == SHARED else ":blue-badge[This clinic]"
        )
        st.markdown(f"**{without_images(passage.doc_id)}** {scope}")
        st.caption(f"{without_images(passage.source)}, relevance {passage.score:.2f}")
        st.markdown(without_images(excerpt(passage.text)))


def excerpt(text: str) -> str:
    """The start of a passage, cut at a word, so a card stays short."""
    if len(text) <= EXCERPT_CHARS:
        return text
    return text[:EXCERPT_CHARS].rsplit(" ", 1)[0] + "…"


def render_triples(triples: list[Triple]) -> None:
    with st.expander(f"Knowledge-graph facts used ({len(triples)})", icon=":material/hub:"):
        rows = [
            {
                "Subject": triple.subject,
                "Relation": triple.predicate,
                "Object": triple.object,
                "Scope": triple.tenant_scope,
                "Source": triple.source,
            }
            for triple in triples
        ]
        st.dataframe(rows, hide_index=True)


def follow_ups(turn: dict[str, Any]) -> list[str]:
    """Questions to ask next, each complete on its own: the assistant keeps no memory between questions."""
    response: ClinicalQueryResponse = turn["response"]
    questions = []
    if response.prognosis is not None:
        questions.append(f"Which findings raise the readmission risk of {response.prognosis.patient_id}?")
    own = [passage for passage in response.citations if passage.tenant_id == response.tenant_id]
    if own:
        questions.append(f"Summarise {own[0].doc_id} as steps for the ward team.")
    # A checklist fits a clinical answer, not a count from the records.
    if response.sql is None and len(turn["question"]) <= FOLLOW_UP_QUESTION_CHARS:
        questions.append(f"Make a short checklist for this: {turn['question']}")
    return [without_images(question) for question in questions]
