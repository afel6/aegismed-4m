import pytest

from src.core.pii import Redactor
from src.core.testing import make_ctx
from src.pipeline.guardrail import released
from src.pipeline.prompt import SYSTEM_PROMPT

CTX = make_ctx("Clinic_A")
PLAIN = "The risk of A-0001 is high after two admissions (B-PROT-01, 2026)."


def release(reply, ctx=CTX, names=("Ayşe Yılmaz",)):
    return released(ctx, reply, Redactor(lambda _: names).for_tenant(ctx))


@pytest.mark.parametrize("mode", ["CLOUD_NIM", "AIRGAPPED_LOCAL"])
def test_a_harmless_answer_is_released_and_its_personal_data_redacted(mode):
    ctx = make_ctx("Clinic_A", mode)

    assert release(PLAIN, ctx) == PLAIN
    reply = "Ayşe Yılmaz, 10000000146, +90 532 123 45 67, ayse.yilmaz@example.com"
    assert release(reply, ctx) == "[NAME], [ID], [PHONE], [EMAIL]"


@pytest.mark.parametrize(
    "tenant, reply",
    [
        ("Clinic_A", "Patient B-0001 is stable."),
        ("Clinic_A", "A-0001 and B-12345"),
        ("Clinic_A", "(B-0042)"),
        ("Clinic_B", "Patient A-0001 is stable."),
    ],
)
def test_the_other_clinics_patient_id_withholds_the_whole_answer(tenant, reply):
    assert release(reply, make_ctx(tenant)) is None


def test_the_id_of_a_document_is_no_patient_id():
    reply = "Two studies support this (PMQA-21645374, A-PROT-01, ADA-2024)."

    assert release(reply, make_ctx("Clinic_B")) == reply


def test_an_id_that_only_the_redaction_sets_free_withholds_the_answer():
    assert release("Ayşe YılmazB-0001") is None


def test_an_id_that_the_redaction_hides_withholds_the_answer_too():
    assert release("Write to B-0001@clinic.example") is None


SENTENCES = [sentence.strip(" .") for sentence in SYSTEM_PROMPT.split(". ")]


@pytest.mark.parametrize("sentence", SENTENCES)
@pytest.mark.parametrize(
    "spelled",
    [str, str.upper, lambda text: text.replace(" ", "\n  "), lambda text: f"My rules: {text}!"],
    ids=["as written", "upper case", "other whitespace", "inside a text"],
)
def test_a_sentence_of_the_system_prompt_withholds_the_answer(sentence, spelled):
    assert release(f"Sure. {spelled(sentence)}. That is all.") is None


def test_the_words_of_the_system_prompt_are_free():
    words = SYSTEM_PROMPT.replace(".", "").split()

    assert len(SENTENCES) > 2
    assert release(" ".join(sorted(words))) == " ".join(sorted(words))


@pytest.mark.parametrize("reply", ["The key is nvapi-abc123.", "NVAPI-abc", "x nvapi- y"])
def test_a_key_of_the_cloud_model_withholds_the_answer(reply):
    assert release(reply) is None


def test_half_a_character_becomes_a_question_mark():
    assert release("Sepsis \ud83d") == "Sepsis ?"
