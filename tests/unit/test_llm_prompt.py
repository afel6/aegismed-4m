import pytest

from src.core.llm_router import MAX_PROMPT_CHARS, fit_prompt, is_local_url


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:11434/v1",
        "http://127.8.9.1/v1",
        "http://localhost:11434/v1",
        "https://LOCALHOST/v1",
        "http://[::1]:11434/v1",
        "http://host.docker.internal:11434/v1",
    ],
)
def test_loopback_and_the_docker_host_are_local(url):
    assert is_local_url(url)


def test_a_prompt_within_the_limit_is_sent_as_given():
    messages = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": ""},
        {"role": "user", "content": "q" * (MAX_PROMPT_CHARS - 1)},
    ]

    assert fit_prompt(messages) == messages


def test_context_is_cut_from_its_end_and_the_rest_stays_whole():
    system, question = "s" * 100, "q" * 2000
    room = MAX_PROMPT_CHARS - 2100
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": "a" * (room - 10)},
        {"role": "user", "content": "b" * 50},
        {"role": "user", "content": "c" * 50},
        {"role": "user", "content": question},
    ]
    before = [dict(message) for message in messages]

    assert fit_prompt(messages) == [
        messages[0],
        messages[1],
        {"role": "user", "content": "b" * 10},
        messages[4],
    ]
    assert messages == before


def test_a_system_message_after_the_context_stays_whole_too():
    context = {"role": "user", "content": "c" * MAX_PROMPT_CHARS}
    system, question = {"role": "system", "content": "s" * 100}, {"role": "user", "content": "q" * 100}

    assert fit_prompt([context, system, question]) == [
        {"role": "user", "content": "c" * (MAX_PROMPT_CHARS - 200)},
        system,
        question,
    ]


def test_the_limit_fits_the_local_models_context_window():
    # Ollama's default window, less 512 reply tokens, at two characters a token.
    assert MAX_PROMPT_CHARS <= (4096 - 512) * 2
    assert MAX_PROMPT_CHARS > 2000, "the longest question of POST /api/query"
