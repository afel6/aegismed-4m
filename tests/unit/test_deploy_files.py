"""The container files: what is published, what each container is given, and what stays out of the image."""

import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
APP_SERVICES = ["api", "ui", "bootstrap"]
SECRET_NAME = re.compile(r"PASSWORD|KEY|TOKEN|SECRET|_URL$")


def _text(name):
    return (ROOT / name).read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def services():
    return yaml.safe_load(_text("docker-compose.yml"))["services"]


def test_every_published_port_is_on_this_machine_only(services):
    ports = {name: service.get("ports", []) for name, service in services.items()}
    assert all(port.startswith("127.0.0.1:") for published in ports.values() for port in published)
    assert ports["api"] == ["127.0.0.1:8000:8000"] and ports["ui"] == ["127.0.0.1:8501:8501"]
    assert ports["postgres"] == ["127.0.0.1:${POSTGRES_HOST_PORT:-5432}:5432"]
    assert ports["qdrant"] == ["127.0.0.1:${QDRANT_HOST_PORT:-6333}:6333"]


def test_the_env_example_names_the_host_ports_of_the_stores():
    lines = _text(".env.example").splitlines()
    assert "POSTGRES_HOST_PORT=5432" in lines and "QDRANT_HOST_PORT=6333" in lines


def test_the_compose_file_holds_no_password_or_key(services):
    for name, service in services.items():
        for variable, value in service.get("environment", {}).items():
            if not SECRET_NAME.search(variable) or value is None:  # without a value it is taken from .env
                continue
            if "://" in value:
                credentials = re.search(r"://([^/]*)@", value)
                assert credentials is None or re.fullmatch(r"\w+:\$\{\w+:\?[^}]*\}", credentials[1]), (
                    name,
                    value,
                )
            else:
                assert re.fullmatch(r"\$\{\w+:\?[^}]*\}", value), (name, variable)
    assert all("env_file" not in service for service in services.values())


def test_the_containers_reach_each_other_by_service_name(services):
    for name in ("api", "bootstrap"):
        environment = services[name]["environment"]
        assert "@postgres:5432/" in environment["POSTGRES_URL"]
        assert environment["QDRANT_URL"] == "http://qdrant:6333"
    assert services["ui"]["environment"]["API_URL"] == "http://api:8000"
    assert services["api"]["environment"]["OLLAMA_BASE_URL"] == "http://host.docker.internal:11434/v1"
    assert services["api"]["extra_hosts"] == ["host.docker.internal:host-gateway"]


def test_only_the_bootstrap_run_gets_the_owner_of_the_tables(services):
    for name in APP_SERVICES:
        given = [variable for variable in services[name]["environment"] if "OWNER" in variable]
        assert given == (["POSTGRES_OWNER_URL"] if name == "bootstrap" else []), name
    assert "NVIDIA_NIM_API_KEY" not in services["ui"]["environment"]
    assert "NVIDIA_NIM_API_KEY" not in services["bootstrap"]["environment"]


def test_the_start_order(services):
    bootstrap, api, ui = (services[name]["depends_on"] for name in ("bootstrap", "api", "ui"))
    for waiting in (bootstrap, api):
        assert waiting["postgres"] == {"condition": "service_healthy"}
        assert waiting["qdrant"] == {"condition": "service_started"}
    # The gateway looks for the models when it starts; a failed bootstrap run does not keep it from starting.
    assert api["bootstrap"] == {"condition": "service_completed_successfully", "required": False}
    assert ui == {"api": {"condition": "service_healthy"}}


def test_the_gateway_and_the_ui_are_checked_for_health(services):
    assert "http://127.0.0.1:8000/api/health" in services["api"]["healthcheck"]["test"][-1]
    assert "http://127.0.0.1:8501/_stcore/health" in services["ui"]["healthcheck"]["test"][-1]


def test_a_failing_bootstrap_is_not_restarted(services):
    assert services["bootstrap"]["restart"] == "no"
    assert "always" not in {service.get("restart") for service in services.values()}


def test_postgres_has_a_memory_limit_and_comes_back_when_it_is_killed(services):
    assert services["postgres"].get("mem_limit") == "1g"
    assert services["postgres"].get("restart") == "unless-stopped"


def test_one_image_serves_the_three_and_the_bootstrap_service_builds_it(services):
    assert len({services[name]["image"] for name in APP_SERVICES}) == 1
    assert [name for name in services if "build" in services[name]] == ["bootstrap"]
    assert {services[name]["pull_policy"] for name in APP_SERVICES} == {"never"}


def test_weights_and_the_embedder_cache_are_kept_in_volumes(services):
    volumes = yaml.safe_load(_text("docker-compose.yml"))["volumes"]
    assert {"models", "model_cache"} <= set(volumes)
    for name in ("api", "bootstrap"):
        targets = {mount.split(":")[0]: mount.split(":")[1] for mount in services[name]["volumes"]}
        assert targets["models"] == "/app/models"
        cache = re.search(r"FASTEMBED_CACHE_PATH=(\S+)", _text("Dockerfile"))[1]
        assert cache.startswith(targets["model_cache"] + "/")


def test_the_image_runs_the_gateway_as_a_user_without_rights():
    lines = _text("Dockerfile").splitlines()
    assert [line for line in lines if line.startswith("FROM")] == ["FROM python:3.12-slim"]
    users = [line for line in lines if line.startswith("USER")]
    assert users and users[-1] not in ("USER root", "USER 0")
    command = next(line for line in lines if line.startswith("CMD"))
    assert '"--factory", "src.api.app:create_app"' in command and '"0.0.0.0"' in command
    assert lines.index("COPY requirements.txt ./") < next(
        i for i, x in enumerate(lines) if x.startswith("COPY src")
    )


def test_secrets_history_and_weights_stay_out_of_the_build():
    ignored = _text(".dockerignore").splitlines()
    secrets_and_data = {".git", "**/.env*", "models", "eval/results"}
    caches = {".venv", "**/__pycache__", "**/.pytest_cache", "**/.ruff_cache"}
    not_needed = {"tests", ".superpowers", ".team"}
    assert secrets_and_data | caches | not_needed <= set(ignored)
