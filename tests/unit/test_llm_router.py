import asyncio
import base64
import logging
from contextlib import ExitStack

import pytest
from model_server import HANG_S, completion, model_server, models

from src.core import llm_router
from src.core.errors import LLMUnavailableError
from src.core.llm_router import MAX_PROMPT_CHARS, LLMRouter, is_local_url
from src.core.settings import Settings
from src.core.testing import make_ctx

KEY = "nvapi-test-key"
QUESTION = "Why is patient A-0001 at risk?"
MESSAGES = [{"role": "system", "content": "Answer briefly."}, {"role": "user", "content": QUESTION}]
CLOUD = make_ctx("Clinic_A", "CLOUD_NIM")
LOCAL = make_ctx("Clinic_A", "AIRGAPPED_LOCAL")


@pytest.fixture
def servers():
    """The stand-ins for NIM and Ollama."""
    with ExitStack() as stack:
        yield stack.enter_context(model_server()), stack.enter_context(model_server())


@pytest.fixture
def nim(servers):
    return servers[0]


@pytest.fixture
def ollama(servers):
    return servers[1]


def settings(servers, **changes):
    values = {
        "MODE": "AIRGAPPED_LOCAL",
        "NVIDIA_NIM_API_KEY": KEY,
        "NIM_BASE_URL": servers[0].url,
        "NIM_CHAT_MODEL": "nim/chat",
        "NIM_VISION_MODEL": "nim/vision",
        "OLLAMA_BASE_URL": servers[1].url,
        "OLLAMA_CHAT_MODEL": "qwen2.5:3b",
    }
    return Settings(_env_file=None, **{**values, **changes})


@pytest.fixture
def router(servers):
    return LLMRouter(settings(servers))


# --- where a prompt goes ---


def test_cloud_chat_goes_to_nim_with_its_key_and_model(router, nim, ollama):
    nim.body = completion("Because of B12.")

    assert router.chat(CLOUD, MESSAGES, max_tokens=64) == "Because of B12."

    (request,) = nim.requests
    assert request["path"] == "/v1/chat/completions"
    assert request["headers"]["authorization"] == f"Bearer {KEY}"
    assert request["body"] == {
        "model": "nim/chat",
        "messages": MESSAGES,
        "max_tokens": 64,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    assert ollama.requests == []


def test_cloud_chat_leaves_thinking_alone_when_the_setting_is_off(servers, nim):
    router = LLMRouter(settings(servers, NIM_DISABLE_THINKING=False))

    router.chat(CLOUD, MESSAGES, max_tokens=64)

    (request,) = nim.requests
    assert request["body"] == {"model": "nim/chat", "messages": MESSAGES, "max_tokens": 64}


def test_cloud_chat_sends_1024_max_tokens_by_default(router, nim):
    router.chat(CLOUD, MESSAGES)

    (request,) = nim.requests
    assert request["body"]["max_tokens"] == 1024


@pytest.mark.parametrize("asked, sent", [(2000, 512), (100, 100)])
def test_air_gapped_chat_caps_max_tokens_at_512(router, ollama, asked, sent):
    router.chat(LOCAL, MESSAGES, max_tokens=asked)

    (request,) = ollama.requests
    assert request["body"]["max_tokens"] == sent


def test_air_gapped_chat_goes_to_ollama_without_the_cloud_key(router, nim, ollama):
    ollama.body = completion("Yerel yanıt")

    assert router.chat(LOCAL, MESSAGES) == "Yerel yanıt"

    (request,) = ollama.requests
    assert request["path"] == "/v1/chat/completions"
    assert request["body"] == {"model": "qwen2.5:3b", "messages": MESSAGES, "max_tokens": 512}
    assert KEY not in str(request["headers"])
    assert nim.requests == []


@pytest.mark.parametrize("configured", ["CLOUD_NIM", "AIRGAPPED_LOCAL"])
def test_the_requests_mode_decides_not_the_configured_one(servers, configured):
    router = LLMRouter(settings(servers, MODE=configured))

    router.chat(LOCAL, MESSAGES)

    assert [len(server.requests) for server in servers] == [0, 1]


@pytest.mark.parametrize("ctx", [CLOUD, LOCAL])
def test_json_mode_asks_for_a_json_object(router, servers, ctx):
    router.chat(ctx, MESSAGES, json_mode=True)

    ((request,),) = [server.requests for server in servers if server.requests]
    assert request["body"]["response_format"] == {"type": "json_object"}


def test_cloud_without_a_key_sends_nothing(servers, nim):
    router = LLMRouter(settings(servers, NVIDIA_NIM_API_KEY=""))

    with pytest.raises(LLMUnavailableError, match="^The cloud model is not set up: its API key is missing.$"):
        router.chat(CLOUD, MESSAGES)
    assert nim.requests == []


# --- air-gapped means this machine ---


@pytest.mark.parametrize(
    "url",
    [
        "https://integrate.api.nvidia.com/v1",
        "http://192.168.1.10:11434/v1",
        "http://0.0.0.0:11434/v1",
        "http://127.0.0.1.evil.test/v1",
        "http://localhost.evil.test/v1",
        "http://localhost@evil.test/v1",
        "http://evil.test/127.0.0.1",
        "http://evil.test#@127.0.0.1",
        "http://2130706433/v1",
        "ftp://127.0.0.1/v1",
        "127.0.0.1:11434/v1",
        "http://[::1",
        "",
    ],
)
def test_every_other_url_is_not_local_and_gets_no_request(servers, monkeypatch, url):
    def client(**_):
        raise AssertionError("no client may be made")

    monkeypatch.setattr(llm_router, "AsyncOpenAI", client)
    router = LLMRouter(settings(servers, OLLAMA_BASE_URL=url))

    assert not is_local_url(url)
    with pytest.raises(LLMUnavailableError) as raised:
        router.chat(LOCAL, MESSAGES)
    assert str(raised.value) == "The local model is not set up: its address is not on this machine."
    assert router.ready("AIRGAPPED_LOCAL") is False


@pytest.mark.parametrize("ctx", [CLOUD, LOCAL])
def test_a_redirect_is_not_followed(router, nim, ollama, ctx):
    asked, other = (nim, ollama) if ctx is CLOUD else (ollama, nim)
    asked.status, asked.headers = 307, {"location": f"{other.url}/chat/completions"}

    with pytest.raises(LLMUnavailableError):
        router.chat(ctx, MESSAGES)
    assert (len(asked.requests), other.requests) == (1, [])


def test_a_proxy_setting_is_ignored_in_air_gapped_mode(router, nim, ollama, monkeypatch):
    for name in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.setenv(name, nim.url.removesuffix("/v1"))
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)

    assert router.chat(LOCAL, MESSAGES) == "ok"
    assert (len(ollama.requests), nim.requests) == (1, [])


@pytest.mark.parametrize("ctx, key", [(CLOUD, KEY), (LOCAL, "ollama")])
def test_another_providers_key_organization_and_project_are_not_sent(router, servers, monkeypatch, ctx, key):
    monkeypatch.setenv("OPENAI_ORG_ID", "other-org")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "other-project")
    monkeypatch.setenv(
        "OPENAI_CUSTOM_HEADERS", "Authorization: Bearer other-key\nauthorization: Bearer other-key"
    )

    router.chat(ctx, MESSAGES)

    ((request,),) = [server.requests for server in servers if server.requests]
    assert request["headers"].get_all("authorization") == [f"Bearer {key}"]
    assert "other-" not in str(request["headers"])


def test_where_a_call_goes_is_shown_without_the_key(router):
    assert KEY not in repr(router._target("CLOUD_NIM"))


# --- vision ---


def test_cloud_vision_sends_the_prompt_and_the_image(router, nim):
    nim.body = completion("{}")
    image = b"\x89PNG\r\n\x00\xff"

    assert router.chat_vision(CLOUD, "Read the report.", image, "image/png") == "{}"

    (request,) = nim.requests
    assert request["headers"]["authorization"] == f"Bearer {KEY}"
    assert request["body"]["model"] == "nim/vision"
    assert "chat_template_kwargs" not in request["body"]
    assert request["body"]["messages"] == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Read the report."},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{base64.b64encode(image).decode()}"},
                },
            ],
        }
    ]


def test_cloud_vision_leaves_4096_tokens_for_reasoning_and_the_answer(router, nim):
    # The vision model thinks before it answers; a live lab image took 1031-1132 tokens in all.
    nim.body = completion("{}")

    router.chat_vision(CLOUD, "Read the report.", b"\x89PNG", "image/png")

    (request,) = nim.requests
    assert request["body"]["max_tokens"] == 4096


def test_air_gapped_vision_is_unavailable_and_sends_nothing(router, nim, ollama):
    with pytest.raises(LLMUnavailableError) as raised:
        router.chat_vision(LOCAL, "Read the report.", b"\x89PNG", "image/png")

    assert str(raised.value) == "The vision model is not available in air-gapped mode."
    assert nim.requests == ollama.requests == []


# --- failures ---


UNAVAILABLE = "The language model is unavailable."


@pytest.mark.parametrize("status", [400, 401, 404, 408, 409, 429, 500, 503])
def test_an_error_status_is_unavailable_after_one_request(router, nim, status):
    nim.status, nim.body = status, b'{"error": {"message": "secret detail"}}'

    with pytest.raises(LLMUnavailableError) as raised:
        router.chat(CLOUD, MESSAGES)
    assert str(raised.value) == UNAVAILABLE
    assert len(nim.requests) == 1


@pytest.mark.parametrize(
    "body",
    [
        b"",
        b"not json",
        b"<html>",
        b"[]",
        b"{}",
        b"null",
        b'"text"',
        b"\xff\xfe",
        b'{"choices": []}',
        b'{"choices": null}',
        b'{"choices": [null]}',
        b'{"choices": [{"message": null}]}',
        completion(None),
        completion(""),
        completion(" \n"),
        completion(7),
        completion(["x"]),
    ],
)
def test_a_reply_without_text_is_unavailable(router, nim, body):
    nim.body = body

    with pytest.raises(LLMUnavailableError) as raised:
        router.chat(CLOUD, MESSAGES)
    assert str(raised.value) == UNAVAILABLE


@pytest.mark.parametrize("content_type", ["text/html", "text/plain"])
def test_a_page_instead_of_json_is_unavailable(router, nim, content_type):
    nim.headers, nim.body = {"content-type": content_type}, b"<html>sign in</html>"

    with pytest.raises(LLMUnavailableError):
        router.chat(CLOUD, MESSAGES)


@pytest.mark.parametrize("call", ["chat", "vision"])
def test_a_stopped_server_is_unavailable(servers, call):
    with model_server() as stopped:
        router = LLMRouter(settings(servers, NIM_BASE_URL=stopped.url))

    with pytest.raises(LLMUnavailableError) as raised:
        if call == "chat":
            router.chat(CLOUD, MESSAGES)
        else:
            router.chat_vision(CLOUD, "Read.", b"\x89PNG", "image/png")
    assert str(raised.value) == UNAVAILABLE


def test_a_reply_that_keeps_trickling_is_cut_at_the_limit(router, nim, monkeypatch):
    monkeypatch.setattr(llm_router, "LLM_TIMEOUT_S", 5.0)
    nim.hold = True  # a byte every 50 ms: no single read ever waits long

    with pytest.raises(LLMUnavailableError) as raised:
        router.chat(CLOUD, MESSAGES)
    assert str(raised.value) == UNAVAILABLE
    assert nim.hung_up.wait(HANG_S), "the call is aborted, not only left behind"


def test_a_reply_that_completes_after_the_limit_is_refused(router, nim, monkeypatch):
    clock = iter([100.0, 100.0 + llm_router.LLM_TIMEOUT_S + 0.001])
    monkeypatch.setattr(llm_router, "monotonic", lambda: next(clock))

    with pytest.raises(LLMUnavailableError):
        router.chat(CLOUD, MESSAGES)
    assert len(nim.requests) == 1


def test_a_caller_with_a_running_event_loop_gets_its_reply(router):
    async def ask():
        return router.chat(CLOUD, MESSAGES)

    assert asyncio.run(ask()) == "ok"


def test_no_log_line_holds_the_prompt_the_key_or_the_reply(router, nim, caplog):
    caplog.set_level(logging.DEBUG)
    nim.body = completion("secret reply")
    router.chat(CLOUD, MESSAGES)
    nim.status, nim.body = 500, b'{"error": {"message": "secret detail"}}'
    with pytest.raises(LLMUnavailableError):
        router.chat(CLOUD, MESSAGES)

    for text in (QUESTION, KEY, "secret reply", "secret detail"):
        assert text not in caplog.text
    assert [record.getMessage() for record in caplog.records if record.name == llm_router.__name__] == [
        "model call failed: InternalServerError"
    ]


# --- the prompt's length ---


@pytest.mark.parametrize("roles", [["system", "user"], ["user"]])
def test_a_prompt_too_long_without_its_context_is_refused(router, nim, roles):
    messages = [{"role": role, "content": "x"} for role in roles[:-1]]
    messages.append({"role": "user", "content": "q" * (MAX_PROMPT_CHARS + 1)})

    with pytest.raises(LLMUnavailableError) as raised:
        router.chat(CLOUD, messages)
    assert str(raised.value) == "The question is too long for the language model."
    assert nim.requests == []


@pytest.mark.parametrize("ctx", [CLOUD, LOCAL])
def test_a_long_prompt_reaches_the_model_cut_with_its_question_whole(router, servers, ctx):
    context = {"role": "user", "content": "c" * (2 * MAX_PROMPT_CHARS)}

    router.chat(ctx, [MESSAGES[0], context, MESSAGES[1]])

    ((request,),) = [server.requests for server in servers if server.requests]
    sent = request["body"]["messages"]
    assert (sent[0], sent[-1]) == (MESSAGES[0], MESSAGES[1])
    assert sum(len(message["content"]) for message in sent) == MAX_PROMPT_CHARS


# --- ready ---


@pytest.mark.parametrize(
    "mode, listed, ready",
    [
        ("AIRGAPPED_LOCAL", ["qwen2.5:3b", "other"], True),
        ("AIRGAPPED_LOCAL", ["qwen2.5:7b"], False),
        ("AIRGAPPED_LOCAL", [], False),
        ("CLOUD_NIM", ["nim/vision", "nim/chat"], True),
        ("CLOUD_NIM", ["nim/chat"], False),
        ("CLOUD_NIM", ["nim/vision"], False),
    ],
)
def test_ready_when_every_model_of_the_mode_is_listed(router, nim, ollama, mode, listed, ready):
    asked, other = (nim, ollama) if mode == "CLOUD_NIM" else (ollama, nim)
    asked.body = models(*listed)

    assert router.ready(mode) is ready
    assert router.ready(mode, vision=False) is (ready or listed == ["nim/chat"])
    assert [request["path"] for request in asked.requests] == ["/v1/models"] * 2
    assert other.requests == []


def test_a_local_model_named_without_a_tag_is_the_latest_one(servers, ollama):
    ollama.body = models("llama3:latest")

    assert LLMRouter(settings(servers, OLLAMA_CHAT_MODEL="llama3")).ready("AIRGAPPED_LOCAL") is True


def test_not_ready_without_a_key(servers, nim):
    assert LLMRouter(settings(servers, NVIDIA_NIM_API_KEY="")).ready("CLOUD_NIM") is False
    assert nim.requests == []


@pytest.mark.parametrize("status, body", [(500, b"{}"), (401, b"{}"), (200, b"not json"), (200, b"{}")])
def test_not_ready_when_the_list_cannot_be_read(router, nim, status, body):
    nim.status, nim.body = status, body

    assert router.ready("CLOUD_NIM") is False


def test_not_ready_when_the_list_does_not_end(router, nim, monkeypatch):
    monkeypatch.setattr(llm_router, "READY_TIMEOUT_S", 5.0)
    nim.hold = True

    assert router.ready("CLOUD_NIM") is False
    assert nim.hung_up.wait(HANG_S)
