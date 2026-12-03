"""The model router: NVIDIA NIM in cloud mode, Ollama on this machine in air-gapped mode.

Both speak the OpenAI API, so one client serves both. Every failure is an LLMUnavailableError with one
friendly line; the log gets the kind of the failure, never a prompt, a reply or a key.
"""

import asyncio
import base64
import ipaddress
import logging
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from time import monotonic
from typing import Any, NamedTuple

import httpx
from openai import AsyncOpenAI, DefaultAsyncHttpxClient, Omit
from pydantic import SecretStr

from src.core.errors import LLMUnavailableError
from src.core.ports import LLMClient
from src.core.schemas import Mode, TenantContext
from src.core.settings import Settings

log = logging.getLogger(__name__)

# The longest a model call may take, from its start to the last byte of the reply.
LLM_TIMEOUT_S = 120.0
READY_TIMEOUT_S = 3.0
# Ollama's context window is 4096 tokens by default on a small GPU, and it drops the middle of a longer prompt
# without an error. Less LOCAL_MAX_TOKENS reply tokens and the chat template, at about two characters a token.
MAX_PROMPT_CHARS = 7000
LOCAL_MAX_TOKENS = 512
# The vision model reasons before it answers, and its reasoning counts against max_tokens: at 1024 a lab
# report ran out before the answer. Thinking stays on, because with it off the model writes its reasoning
# into the answer.
VISION_MAX_TOKENS = 4096

_LOCAL_NAMES = ("localhost", "host.docker.internal")
_LOCAL_KEY = SecretStr("ollama")  # Ollama reads no key, the client library requires one
_UNAVAILABLE = "The language model is unavailable."


class _Target(NamedTuple):
    base_url: str
    api_key: SecretStr
    chat_model: str
    vision_model: str | None


class LLMRouter(LLMClient):
    """The LLMClient of the running service; the context's mode picks the server of each call."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def chat(
        self,
        ctx: TenantContext,
        messages: list[dict[str, str]],
        *,
        json_mode: bool = False,
        max_tokens: int = 1024,
    ) -> str:
        target = self._target(ctx.mode)
        if ctx.mode == "AIRGAPPED_LOCAL":
            max_tokens = min(max_tokens, LOCAL_MAX_TOKENS)
        request = {"model": target.chat_model, "messages": fit_prompt(messages), "max_tokens": max_tokens}
        if ctx.mode == "CLOUD_NIM" and self._settings.NIM_DISABLE_THINKING:
            # The client sends extra_body's keys at the top level of the request's JSON.
            request = {**request, "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}
        if json_mode:
            request = {**request, "response_format": {"type": "json_object"}}
        return _complete(target, request)

    def chat_vision(self, ctx: TenantContext, prompt: str, image_bytes: bytes, mime: str) -> str:
        target = self._target(ctx.mode)
        if target.vision_model is None:
            raise LLMUnavailableError("The vision model is not available in air-gapped mode.")
        image_url = f"data:{mime};base64,{base64.b64encode(image_bytes).decode('ascii')}"
        content = [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": image_url}},
        ]
        messages = [{"role": "user", "content": content}]
        return _complete(
            target, {"model": target.vision_model, "messages": messages, "max_tokens": VISION_MAX_TOKENS}
        )

    def ready(self, mode: Mode, *, vision: bool = True) -> bool:
        """True when the mode's server lists every model the mode needs; `vision` False asks for chat only."""
        try:
            target = self._target(mode)
            listed = _within(READY_TIMEOUT_S, lambda: _list_models(target))
        except Exception as error:  # whatever the reason, the model is not ready to answer
            log.info("model not ready: %s", type(error).__name__)
            return False
        needed = [target.chat_model, target.vision_model] if vision else [target.chat_model]
        # Ollama lists a model named without a tag as its "latest" one.
        return all(model in listed or f"{model}:latest" in listed for model in needed if model is not None)

    def _target(self, mode: Mode) -> _Target:
        settings = self._settings
        if mode == "CLOUD_NIM":
            key = settings.NVIDIA_NIM_API_KEY
            if not key.get_secret_value():
                raise LLMUnavailableError("The cloud model is not set up: its API key is missing.")
            return _Target(settings.NIM_BASE_URL, key, settings.NIM_CHAT_MODEL, settings.NIM_VISION_MODEL)
        if not is_local_url(settings.OLLAMA_BASE_URL):
            raise LLMUnavailableError("The local model is not set up: its address is not on this machine.")
        return _Target(settings.OLLAMA_BASE_URL, _LOCAL_KEY, settings.OLLAMA_CHAT_MODEL, None)


def is_local_url(url: str) -> bool:
    """True for an http(s) url whose host is a loopback address, localhost or the Docker host."""
    try:
        parsed = httpx.URL(url)
        if parsed.scheme not in ("http", "https"):
            return False
        return parsed.host in _LOCAL_NAMES or ipaddress.ip_address(parsed.host).is_loopback
    except (httpx.InvalidURL, ValueError):
        return False


def fit_prompt(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    """The messages cut to MAX_PROMPT_CHARS characters of content in all.

    System messages and the last message (the question) are never cut. Every message between them is context,
    best first: it is cut from its end, and a message with nothing left is dropped.
    """
    if sum(len(message["content"]) for message in messages) <= MAX_PROMPT_CHARS:
        return messages
    last = len(messages) - 1
    whole = [index == last or message["role"] == "system" for index, message in enumerate(messages)]
    room = MAX_PROMPT_CHARS - sum(len(m["content"]) for m, kept in zip(messages, whole, strict=True) if kept)
    if room < 0:
        raise LLMUnavailableError("The question is too long for the language model.")
    fitted = []
    for message, kept in zip(messages, whole, strict=True):
        content = message["content"] if kept else message["content"][:room]
        room -= 0 if kept else len(content)
        if kept or content:
            fitted.append({**message, "content": content})
    return fitted


def _complete(target: _Target, request: dict[str, Any]) -> str:
    """The reply text of one chat completion, asked for once."""
    try:
        reply = _within(LLM_TIMEOUT_S, lambda: _create(target, request))
        text = reply.choices[0].message.content
        if not isinstance(text, str) or not text.strip():
            raise ValueError("no text in the reply")
    except Exception as error:  # the client raises many kinds of error and a reply can have any shape
        log.warning("model call failed: %s", type(error).__name__)
        raise LLMUnavailableError(_UNAVAILABLE) from None
    return text


async def _create(target: _Target, request: dict[str, Any]) -> Any:
    async with _client(target, LLM_TIMEOUT_S) as client:
        return await client.chat.completions.create(**request)


async def _list_models(target: _Target) -> set[str]:
    async with _client(target, READY_TIMEOUT_S) as client:
        return {model.id async for model in await client.models.list()}


def _client(target: _Target, limit_s: float) -> AsyncOpenAI:
    """A client that asks once, at the target's address only: no retry, no redirect, no proxy from the
    environment in air-gapped mode."""
    http_client = DefaultAsyncHttpxClient(
        timeout=limit_s, follow_redirects=False, trust_env=not is_local_url(target.base_url)
    )
    key = target.api_key.get_secret_value()
    # The client also takes these headers from OPENAI_* variables, where they belong to another provider.
    own_headers = {"Authorization": f"Bearer {key}", "OpenAI-Organization": Omit(), "OpenAI-Project": Omit()}
    return AsyncOpenAI(
        base_url=target.base_url,
        api_key=key,
        default_headers=own_headers,
        timeout=limit_s,
        max_retries=0,
        http_client=http_client,
    )


def _within[T](limit_s: float, call: Callable[[], Awaitable[T]]) -> T:
    """The call's result, when the whole of it takes at most limit_s seconds; else TimeoutError.

    It runs on a thread of its own, so a caller with a running event loop may use it too.
    """

    async def limited() -> T:
        async with asyncio.timeout(limit_s):
            return await call()

    started = monotonic()
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        result = pool.submit(lambda: asyncio.run(limited())).result(limit_s)
    finally:
        pool.shutdown(
            wait=False
        )  # a name lookup that hangs cannot be cancelled; the caller does not wait for it
    if monotonic() - started > limit_s:
        raise TimeoutError
    return result
