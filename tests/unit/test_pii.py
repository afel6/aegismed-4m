import unicodedata

import psycopg
import pytest
from redaction import CLOUD, PHONE, VALID_ID, redact

from src.core.errors import LLMUnavailableError
from src.core.pii import RedactingLLM, Redactor
from src.core.testing import FakeLLM, make_ctx

NAMES = {"Clinic_A": ["Ayşe Yılmaz", "İbrahim Işık"], "Clinic_B": ["Deniz Kaya"]}
EMAIL = "ayse.yilmaz@example.com"
LOCAL = make_ctx("Clinic_A", "AIRGAPPED_LOCAL")
DOTTED_LOWER = "İbrahim".lower()  # i and U+0307, as str.lower and a browser write it


# --- Turkish ids ---


@pytest.mark.parametrize("text", [VALID_ID, "12345678950"])
def test_valid_turkish_id_is_replaced(text):
    assert redact(f"Kimlik {text}.") == "Kimlik [ID]."


def test_an_id_touching_letters_is_replaced():
    assert redact(f"TC{VALID_ID}numarası") == "TC[ID]numarası"


@pytest.mark.parametrize(
    "text",
    [
        "10000000147",  # the last digit is wrong
        "10000000157",  # the tenth digit is wrong, the last one fits it
        "01000000090",  # both check digits are right, but it starts with 0
        "1000000014",  # ten digits
        f"1{VALID_ID}",  # inside a longer number
        f"{VALID_ID}1",
    ],
)
def test_other_numbers_are_no_turkish_id(text):
    assert "[ID]" not in redact(text)


# --- emails ---


@pytest.mark.parametrize(
    "email", [EMAIL, "a+b@mail.sub.example.com", "şule@örnek.example.com", "O'Neil_1@ex-ample.example.com"]
)
def test_email_is_replaced(email):
    assert redact(f"Mail {email}.") == "Mail [EMAIL]."


def test_an_id_inside_an_email_goes_with_it():
    assert redact(f"{VALID_ID}@example.com") == "[EMAIL]"


# --- names ---


@pytest.mark.parametrize(
    "text",
    [
        "Ayşe Yılmaz",
        "AYŞE YILMAZ",
        "ayşe yılmaz",
        "ayşe yilmaz",
        "AYŞE YİLMAZ",
        "Ayşe  Yılmaz",
        "Ayşe\nYılmaz",
        "Ayşe Yılmaz",
        unicodedata.normalize("NFD", "Ayşe Yılmaz"),
    ],
)
def test_own_patients_full_name_is_replaced(text):
    assert redact(f"Is {text} at risk?", NAMES["Clinic_A"]) == "Is [NAME] at risk?"


@pytest.mark.parametrize(
    "text",
    [
        "İbrahim Işık",
        "ibrahim ışık",
        "IBRAHIM IŞIK",
        "İBRAHİM IŞIK",
        "ibrahim işik",
        f"{DOTTED_LOWER} ışık",
        unicodedata.normalize("NFD", "İbrahim Işık"),
    ],
)
def test_every_i_is_one_letter(text):
    assert redact(f"{text}!", NAMES["Clinic_A"]) == "[NAME]!"


@pytest.mark.parametrize(
    "stored, text",
    [
        ("Ayşe Yılmaz", "Ayse Yilmaz"),
        ("Ayşe Yılmaz", "AYSE YILMAZ"),
        ("Kâmil Ünlü", "Kamil Ünlü"),
        ("Kâmil Ünlü", "KAMIL UNLU"),
        ("Çağla Öztürk", "Cagla Ozturk"),
        ("ÇAĞLA ÖZTÜRK", "cagla ozturk"),
        ("Ayse Yilmaz", "Ayşe Yılmaz"),  # stored without its diacritics
        ("Nafîz Çelik", "NAFİZ ÇELİK"),
    ],
)
def test_a_letter_and_its_base_letter_are_one(stored, text):
    assert redact(f"Ğğ {text}, ölçüm", [stored]) == "Ğğ [NAME], ölçüm"


@pytest.mark.parametrize("stored", [f"{DOTTED_LOWER} ışık", unicodedata.normalize("NFD", "İbrahim Işık")])
def test_a_stored_name_in_another_unicode_form_matches(stored):
    assert redact("İbrahim Işık", [stored]) == "[NAME]"


def test_the_text_around_a_name_keeps_its_place():
    # İ in lower case is two characters: a fold that grows would shift every later position.
    assert redact("İİİ Ayşe Yılmaz İİİ", NAMES["Clinic_A"]) == "İİİ [NAME] İİİ"
    assert redact("ßßß ﬁ Ayşe Yılmaz ẞ", NAMES["Clinic_A"]) == "ßßß ﬁ [NAME] ẞ"


def test_a_turkish_suffix_does_not_hide_a_name():
    assert redact("Ayşe Yılmaz'ın", NAMES["Clinic_A"]) == "[NAME]'ın"
    assert redact("Ayşe Yılmazın", NAMES["Clinic_A"]) == "[NAME]ın"


def test_the_longer_of_two_names_is_taken():
    assert redact("Can Ali Kaya", ["Can Ali", "Can Ali Kaya"]) == "[NAME]"


def test_a_part_of_a_name_stays():
    assert redact("Ayşe, or Yılmaz", NAMES["Clinic_A"]) == "Ayşe, or Yılmaz"


def test_a_stored_name_is_text_not_a_pattern():
    assert redact("A.e (Yıl", ["A.e (Yıl"]) == "[NAME]"
    assert redact("Axe Kaya", ["A.e Kaya"]) == "Axe Kaya"


def test_empty_stored_names_match_nothing():
    assert redact("HbA1c: 7.2 %, ok", [None, "", "  ", " "]) == "HbA1c: 7.2 %, ok"


def test_a_one_word_name_matches_only_as_a_word():
    assert redact("Can'ın HbA1c", ["Can"]) == "[NAME]'ın HbA1c"
    assert redact("Cancer or volcan", ["Can"]) == "Cancer or volcan"


def test_names_are_the_callers_tenants_only():
    redactor = Redactor(lambda ctx: NAMES[ctx.tenant_id])

    assert redactor.redact(make_ctx("Clinic_A"), "Ayşe Yılmaz, Deniz Kaya") == "[NAME], Deniz Kaya"
    assert redactor.redact(make_ctx("Clinic_B"), "Ayşe Yılmaz, Deniz Kaya") == "Ayşe Yılmaz, [NAME]"


# --- the whole text ---


def test_all_kinds_in_one_text():
    text = f"Ayşe Yılmaz, {VALID_ID}, {PHONE}, {EMAIL}"

    assert redact(text, NAMES["Clinic_A"]) == "[NAME], [ID], [PHONE], [EMAIL]"


def test_a_name_that_holds_a_phone_number_is_replaced_whole():
    assert redact("Ayşe 5321234567 Yılmaz geldi", ["Ayşe 5321234567 Yılmaz"]) == "[NAME] geldi"


def test_text_without_personal_data_stays_as_it_is():
    text = "Why is patient A-0001 at risk? a @ b, x@y"

    assert redact(text, NAMES["Clinic_A"]) == text


def test_redacting_twice_changes_nothing_more():
    once = redact(f"Ayşe Yılmaz {VALID_ID} {PHONE} {EMAIL}", NAMES["Clinic_A"])

    assert redact(once, NAMES["Clinic_A"]) == once


# --- RedactingLLM ---


PII_TEXT = f"Ayşe Yılmaz {VALID_ID} {PHONE} {EMAIL}"
REDACTED = "[NAME] [ID] [PHONE] [EMAIL]"


def wrapped(replies=("ok",), names=lambda ctx: NAMES[ctx.tenant_id]):
    fake = FakeLLM(list(replies))
    return fake, RedactingLLM(fake, Redactor(names))


def test_cloud_chat_sends_no_pii_in_any_message():
    fake, llm = wrapped()
    messages = [
        {"role": "system", "content": f"Context: {PII_TEXT}"},
        {"role": "assistant", "content": PII_TEXT, "name": "Ayşe Yılmaz"},
        {"role": "user", "content": PII_TEXT},
    ]
    before = [dict(message) for message in messages]

    assert llm.chat(CLOUD, messages, json_mode=True, max_tokens=7) == "ok"

    assert fake.calls == [
        {
            "ctx": CLOUD,
            "messages": [
                {"role": "system", "content": f"Context: {REDACTED}"},
                {"role": "assistant", "content": REDACTED, "name": "[NAME]"},
                {"role": "user", "content": REDACTED},
            ],
            "json_mode": True,
            "max_tokens": 7,
        }
    ]
    assert messages == before


def test_a_default_chat_call_reaches_the_model_with_1024_max_tokens():
    fake, llm = wrapped()

    llm.chat(CLOUD, [{"role": "user", "content": "hi"}])

    assert fake.calls[0]["max_tokens"] == 1024


def test_cloud_vision_prompt_is_redacted_and_the_image_is_sent_as_given():
    fake, llm = wrapped()

    assert llm.chat_vision(CLOUD, f"Read it. {PII_TEXT}", b"\x89PNG", "image/png") == "ok"

    assert fake.calls == [
        {"ctx": CLOUD, "prompt": f"Read it. {REDACTED}", "image_bytes": b"\x89PNG", "mime": "image/png"}
    ]


def test_air_gapped_prompts_are_sent_as_given_and_no_name_is_read():
    def names(ctx):
        raise AssertionError("names are not read in air-gapped mode")

    fake, llm = wrapped(["ok", "ok"], names)
    messages = [{"role": "user", "content": PII_TEXT}]

    llm.chat(LOCAL, messages)
    llm.chat_vision(LOCAL, PII_TEXT, b"", "image/png")

    assert [fake.calls[0]["messages"], fake.calls[1]["prompt"]] == [messages, PII_TEXT]


def test_the_names_of_the_contexts_tenant_are_used():
    fake, llm = wrapped()

    llm.chat(make_ctx("Clinic_B", "CLOUD_NIM"), [{"role": "user", "content": "Deniz Kaya"}])

    assert fake.calls[0]["messages"][0]["content"] == "[NAME]"


def test_names_are_read_once_per_call():
    reads = []
    fake, llm = wrapped(names=lambda ctx: reads.append(ctx) or [])

    llm.chat(CLOUD, [{"role": "system", "content": "a"}, {"role": "user", "content": "b"}])

    assert reads == [CLOUD]


@pytest.mark.parametrize("kind", [OSError, psycopg.OperationalError])
@pytest.mark.parametrize("call", ["chat", "chat_vision"])
def test_names_that_cannot_be_read_send_nothing(call, kind, caplog):
    def names(ctx):
        raise kind("password=hunter2")

    fake, llm = wrapped(names=names)

    with pytest.raises(LLMUnavailableError) as raised:
        if call == "chat":
            llm.chat(CLOUD, [{"role": "user", "content": PII_TEXT}])
        else:
            llm.chat_vision(CLOUD, PII_TEXT, b"", "image/png")

    assert fake.calls == []
    assert str(raised.value) == "The language model is unavailable: patient names could not be read."
    assert [record.getMessage() for record in caplog.records] == [
        f"prompt not redacted, not sent: {kind.__name__}"
    ]


def test_an_unavailable_model_stays_unavailable():
    _, llm = wrapped([])

    with pytest.raises(LLMUnavailableError):
        llm.chat(CLOUD, [{"role": "user", "content": "hello"}])
