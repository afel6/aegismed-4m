"""The Ask tab of the UI: greeting, starter and follow-up chips, the composer, history per clinic, the typed
answer, the step list, failures, the risk card, citations and the clinic check."""

import pytest

import ui.chat
from src.core.constants import TENANT_NAMES
from tests.acceptance.test_m7_ui_security import QUESTION
from tests.unit.ui_fakes import (
    ANSWER_STEPS,
    DETAIL,
    LOCK_ICON,
    ask,
    calls,
    chips,
    default_answer,
    markdown_values,
    new_values,
    run,
    select,
    shown_text,
    start_app,
)
from ui.api_client import ApiError
from ui.common import EMPTY_QUESTION_LINE, OS_ERROR_LINE, OTHER_CLINIC_LINE

STEPS_LABEL = "How this answer was made"
BLOCKED_DETAIL = "The answer was withheld by the output guardrail."
A_NAME, B_NAME = TENANT_NAMES["Clinic_A"], TENANT_NAMES["Clinic_B"]


def _chat_text(message):
    return "\n".join(markdown.value for markdown in message.markdown)


def _chat_messages_with(app, text):
    return [message for message in app.chat_message if text in _chat_text(message)]


def _steps_expanders(app):
    return [expander for expander in app.expander if expander.label.startswith(STEPS_LABEL)]


# ---- greeting -------------------------------------------------------------------------------------------


def test_greeting_is_first_chat_message_and_names_the_selected_clinic():
    app = start_app([])
    first = _chat_text(app.chat_message[0])
    assert A_NAME in first

    app = select(app, "Clinic_B")

    first = _chat_text(app.chat_message[0])
    assert B_NAME in first
    assert A_NAME not in first  # catches a greeting built once and kept


# ---- starter chips --------------------------------------------------------------------------------------


def test_starter_chip_sends_its_label_for_the_selected_clinic_and_mode():
    log = []
    app = start_app(log)
    app.selectbox(key="tenant").set_value("Clinic_B")
    app.radio(key="mode").set_value("AIRGAPPED_LOCAL")
    run(app)
    starters = chips(app, "starter_")
    assert len(starters) >= 2
    label = starters[0].label

    app.button(key="starter_0").click()
    run(app)

    assert calls(log, "query") == [("query", "Clinic_B", "AIRGAPPED_LOCAL", label, None)]
    assert _chat_messages_with(app, label), "the label is shown as the user's message"


def test_starter_chips_leave_after_an_answer():
    app = start_app([])
    ask(app, QUESTION)
    assert chips(app, "starter_") == []


def test_starter_chips_return_for_a_clinic_without_questions():
    app = start_app([])
    ask(app, QUESTION)

    app = select(app, "Clinic_B")

    assert len(chips(app, "starter_")) >= 2  # catches one flag for both clinics


# ---- follow-up chips ------------------------------------------------------------------------------------


def test_follow_up_chips_appear_only_after_an_answer():
    app = start_app([])
    assert chips(app, "follow_up_") == []

    ask(app, QUESTION)

    assert len(chips(app, "follow_up_")) >= 1


def test_follow_up_chip_sends_its_label_as_the_next_question():
    log = []
    app = start_app(log)
    ask(app, QUESTION)
    label = chips(app, "follow_up_")[0].label

    app.button(key="follow_up_0").click()
    run(app)

    assert [call[3] for call in calls(log, "query")] == [QUESTION, label]


def test_two_questions_in_a_row_in_one_clinic_run_without_error():
    log = []
    app = start_app(log)
    ask(app, QUESTION)
    ask(app, "And what about creatinine?")
    assert len(calls(log, "query")) == 2


# ---- composer -------------------------------------------------------------------------------------------


def test_composer_clears_after_an_answer():
    app = start_app([])
    ask(app, QUESTION)
    assert app.text_area(key="question").value == ""


def test_whitespace_question_sends_nothing_and_warns():
    log = []
    app = start_app(log)

    ask(app, "   \n ")

    assert calls(log, "query") == []
    assert any(EMPTY_QUESTION_LINE in warning.value for warning in app.warning)


def test_failed_question_is_put_back_in_the_composer():
    app = start_app([], error_before=ApiError(DETAIL))
    ask(app, QUESTION)
    assert app.text_area(key="question").value == QUESTION


# ---- history per clinic ---------------------------------------------------------------------------------


def test_history_belongs_to_the_clinic_that_asked():
    log = []
    app = start_app(log)
    question_a, question_b = "Question asked in clinic A", "Question asked in clinic B"
    ask(app, question_a)
    assert question_a in shown_text(app) and default_answer("Clinic_A") in shown_text(app)

    app = select(app, "Clinic_B")
    assert question_a not in shown_text(app)
    assert default_answer("Clinic_A") not in shown_text(app)
    ask(app, question_b)

    app = select(app, "Clinic_A")
    text = shown_text(app)
    assert question_a in text and default_answer("Clinic_A") in text
    assert question_b not in text and default_answer("Clinic_B") not in text


def test_new_turn_is_saved_before_the_answer_is_typed_out(monkeypatch):
    def broken(text):
        yield text.split()[0]
        raise RuntimeError("typing stopped")

    log = []
    app = start_app(log)
    with monkeypatch.context() as patch:
        patch.setattr(ui.chat, "typed", broken)
        app.text_area(key="question").input(QUESTION)
        app.button(key="ask").click()
        app.run()
        assert app.exception, "the patched typing function was not used"

    run(app)

    text = shown_text(app)
    assert QUESTION in text and default_answer("Clinic_A") in text
    assert len(calls(log, "query")) == 1


# ---- typed answer ---------------------------------------------------------------------------------------


def test_multi_line_markdown_answer_ends_fully_shown():
    answer = "Line one.\n\n- item **two**"
    app = start_app([], answer=answer)
    ask(app, QUESTION)
    assert answer in markdown_values(app)  # catches a typed-out text that stops early


def test_markdown_image_in_an_answer_is_escaped():
    app = start_app([], answer="See ![x](http://e.test/a.png) here.")
    ask(app, QUESTION)

    shown = markdown_values(app) + [caption.value for caption in app.caption]
    assert not any("![" in value for value in shown)
    assert any("!\\[x](http://e.test/a.png)" in value for value in markdown_values(app))


# ---- steps ----------------------------------------------------------------------------------------------

REPEATED_RAG = (
    ("TENANT_VERIFIED", "done", ""),
    ("RAG", "started", ""),
    ("RAG", "done", ""),
    ("ANSWER", "done", ""),
)


def test_each_step_has_one_markdown_in_the_asking_run():
    app = start_app([], steps=REPEATED_RAG)
    before = markdown_values(app)

    ask(app, QUESTION)

    shown = new_values(before, markdown_values(app))
    for step in ANSWER_STEPS:
        assert len([value for value in shown if step in value]) == 1, step  # started and done share a line


def test_steps_expander_lists_each_step_in_stream_order_after_a_rerun():
    app = start_app([], steps=REPEATED_RAG)
    ask(app, QUESTION)

    run(app)

    (expander,) = _steps_expanders(app)
    lines = [markdown.value for markdown in expander.markdown]
    assert len(lines) == len(ANSWER_STEPS)
    assert all(step in line for step, line in zip(ANSWER_STEPS, lines, strict=True))


def test_blocked_step_line_holds_its_detail():
    steps = (("TENANT_VERIFIED", "done", ""), ("ANSWER", "blocked", BLOCKED_DETAIL))
    app = start_app([], steps=steps)
    before = markdown_values(app)

    ask(app, QUESTION)

    shown = new_values(before, markdown_values(app))
    assert any("ANSWER" in value and BLOCKED_DETAIL in value for value in shown)


# ---- failures -------------------------------------------------------------------------------------------


def _failing(error, mid):
    return {"error_mid": error} if mid else {"error_before": error}


@pytest.mark.parametrize("mid", [False, True], ids=["before-stream", "mid-stream"])
def test_other_clinic_patient_shows_a_lock_warning_not_an_error(mid):
    app = start_app([], **_failing(ApiError(DETAIL, 403), mid))
    ask(app, QUESTION)

    locks = [warning for warning in app.warning if warning.icon == LOCK_ICON]
    assert len(locks) == 1 and A_NAME in locks[0].value
    assert len(app.error) == 0


@pytest.mark.parametrize("mid", [False, True], ids=["before-stream", "mid-stream"])
def test_unavailable_model_shows_a_try_again_warning(mid):
    app = start_app([], **_failing(ApiError(DETAIL, 503), mid))
    ask(app, QUESTION)
    assert any(DETAIL in warning.value and "Try again" in warning.value for warning in app.warning)


@pytest.mark.parametrize("mid", [False, True], ids=["before-stream", "mid-stream"])
def test_error_without_status_shows_the_detail_as_an_error(mid):
    app = start_app([], **_failing(ApiError(DETAIL), mid))
    ask(app, QUESTION)
    assert any(DETAIL in error.value for error in app.error)


@pytest.mark.parametrize("mid", [False, True], ids=["before-stream", "mid-stream"])
def test_os_error_shows_one_friendly_error(mid):
    app = start_app([], **_failing(OSError("disk"), mid))
    ask(app, QUESTION)
    assert [error.value for error in app.error] == [OS_ERROR_LINE]


# ---- risk card, citations ---------------------------------------------------------------------------


@pytest.mark.parametrize(("risk", "label", "percent"), [(0.68, "High", "68%"), (0.12, "Low", "12%")])
def test_prognosis_card_shows_risk_patient_and_label(risk, label, percent):
    prognosis = {"patient_id": "A-0007", "readmission_risk": risk, "label": label, "model": "graph-model"}
    app = start_app([], prognosis=prognosis)
    ask(app, QUESTION)
    text = shown_text(app)
    assert percent in text and "A-0007" in text and label in text


def test_each_citation_shows_its_document_and_source():
    citations = (("A-PROT-01", "Istinye diabetes protocol"), ("A-NOTE-07", "Ward round notes"))
    app = start_app([], citations=citations)
    ask(app, QUESTION)
    text = shown_text(app)
    for doc_id, source in citations:
        assert doc_id in text and source in text


# ---- clinic check --------------------------------------------------------------------------------------

LEAK_CASES = [
    {"reply_tenant": "Clinic_B"},
    {"citation_tenant": "Clinic_B", "citations": (("B-PROT-02", "Ankara protocol"),)},
]


@pytest.mark.parametrize("leak", LEAK_CASES, ids=["reply", "citation"])
def test_reply_with_other_clinic_data_is_not_shown(leak):
    app = start_app([], answer="Text from the other clinic.", **leak)
    ask(app, QUESTION)
    assert "Text from the other clinic." not in shown_text(app)
    assert [error.value for error in app.error] == [OTHER_CLINIC_LINE]


# ---- patient id ----------------------------------------------------------------------------------------


def test_patient_id_is_trimmed_before_it_is_sent():
    log = []
    app = start_app(log)
    app.text_input(key="patient_id_Clinic_A").set_value(" A-0003 ")
    ask(app, QUESTION)
    assert calls(log, "query")[0][4] == "A-0003"


def test_empty_patient_id_is_sent_as_none():
    log = []
    app = start_app(log)
    ask(app, QUESTION)
    assert calls(log, "query")[0][4] is None


def test_patient_id_typed_for_one_clinic_is_not_the_other_clinics():
    app = start_app([])
    app.text_input(key="patient_id_Clinic_A").set_value("A-0003")
    run(app)

    app = select(app, "Clinic_B")

    assert app.text_input(key="patient_id_Clinic_B").value == ""
