from pathlib import Path

import pytest
from pydantic import ValidationError

from src.core.settings import Settings, get_settings

KEY = "nvapi-test-key"
DB_PASSWORD = "db-secret"


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch, tmp_path):
    """No setting in the environment, no .env file in the working folder, an empty cache."""
    for name in Settings.model_fields:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_defaults_need_no_environment():
    settings = Settings()

    assert settings.MODE == "AIRGAPPED_LOCAL"
    assert settings.NVIDIA_NIM_API_KEY.get_secret_value() == ""
    assert settings.NIM_BASE_URL == "https://integrate.api.nvidia.com/v1"
    assert settings.OLLAMA_BASE_URL == "http://127.0.0.1:11434/v1"
    assert settings.QDRANT_URL == "http://127.0.0.1:6333"
    assert settings.MODELS_DIR == Path("models")
    assert settings.TRIPLES_PATH == Path("data/med_triples.parquet")


def test_the_default_database_url_is_the_app_role_without_a_password():
    assert Settings().POSTGRES_URL == "postgresql://aegis_app@127.0.0.1:5432/aegismed"


def test_every_setting_is_read_from_the_environment(monkeypatch):
    values = {
        "MODE": "CLOUD_NIM",
        "NVIDIA_NIM_API_KEY": KEY,
        "NIM_BASE_URL": "http://nim.test/v1",
        "NIM_CHAT_MODEL": "chat",
        "NIM_VISION_MODEL": "vision",
        "OLLAMA_BASE_URL": "http://localhost:1/v1",
        "OLLAMA_CHAT_MODEL": "local",
        "POSTGRES_URL": "postgresql://app@db/x",
        "QDRANT_URL": "http://qdrant.test",
        "MODELS_DIR": "weights",
        "TRIPLES_PATH": "t.parquet",
    }
    assert set(values) == set(Settings.model_fields)
    for name, value in values.items():
        monkeypatch.setenv(name, value)

    settings = Settings()

    assert settings.NVIDIA_NIM_API_KEY.get_secret_value() == KEY
    read = {name: str(getattr(settings, name)) for name in values if name != "NVIDIA_NIM_API_KEY"}
    assert read == {name: value for name, value in values.items() if name != "NVIDIA_NIM_API_KEY"}


def test_the_env_file_of_the_working_folder_is_read_and_other_keys_are_ignored():
    Path(".env").write_text("MODE=CLOUD_NIM\nOWNER_DB_PASSWORD=x\nAPI_URL=http://ui\n", encoding="utf-8")

    assert Settings().MODE == "CLOUD_NIM"


@pytest.mark.parametrize("mode", ["cloud_nim", "LOCAL", ""])
def test_any_other_mode_is_refused(monkeypatch, mode):
    monkeypatch.setenv("MODE", mode)

    with pytest.raises(ValidationError):
        Settings()


def test_no_text_form_shows_the_key_or_the_database_password(monkeypatch):
    monkeypatch.setenv("NVIDIA_NIM_API_KEY", KEY)
    monkeypatch.setenv("POSTGRES_URL", f"postgresql://app:{DB_PASSWORD}@db/x")
    settings = Settings()

    for shown in (repr(settings), str(settings)):
        assert KEY not in shown and DB_PASSWORD not in shown


def test_a_settings_error_never_repeats_a_value(monkeypatch):
    monkeypatch.setenv("MODE", KEY)

    with pytest.raises(ValidationError) as raised:
        Settings()

    assert KEY not in str(raised.value)


def test_settings_cannot_be_changed():
    with pytest.raises(ValidationError):
        Settings().MODE = "CLOUD_NIM"


def test_get_settings_reads_the_environment_once(monkeypatch):
    first = get_settings()
    monkeypatch.setenv("MODE", "CLOUD_NIM")

    assert get_settings() is first
