"""Settings of the service, read from the environment and the `.env` file of the working folder."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from src.core.schemas import Mode


class Settings(BaseSettings):
    # An error message never repeats a value: a value put under the wrong name may be a key.
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", frozen=True, hide_input_in_errors=True
    )

    MODE: Mode = "AIRGAPPED_LOCAL"
    NVIDIA_NIM_API_KEY: SecretStr = SecretStr("")
    NIM_BASE_URL: str = "https://integrate.api.nvidia.com/v1"
    NIM_CHAT_MODEL: str = "nvidia/nemotron-3.5-super-vl-120b-a12b"
    NIM_VISION_MODEL: str = "nvidia/nemotron-3.5-super-vl-120b-a12b"
    # The cloud model answers without its reasoning trace, which would take the reply's tokens.
    NIM_DISABLE_THINKING: bool = True
    OLLAMA_BASE_URL: str = "http://127.0.0.1:11434/v1"
    OLLAMA_CHAT_MODEL: str = "qwen2.5:3b"
    # The app role's url; it can hold a password, so repr and str leave it out.
    POSTGRES_URL: str = Field(default="postgresql://aegis_app@127.0.0.1:5432/aegismed", repr=False)
    QDRANT_URL: str = "http://127.0.0.1:6333"
    MODELS_DIR: Path = Path("models")
    TRIPLES_PATH: Path = Path("data/med_triples.parquet")


@lru_cache
def get_settings() -> Settings:
    """The service's settings, read once."""
    return Settings()


def settings_or_exit() -> Settings:
    """`get_settings` for the start of a program: settings that cannot be used end it with one plain line."""
    try:
        return get_settings()
    except ValidationError as error:
        problem = error.errors(include_input=False, include_url=False)[0]
        line = f"Invalid setting {problem['loc'][0]}: {problem['msg']}."
    except (UnicodeDecodeError, OSError):  # of all the settings, only the .env file is a file that is read
        line = "The .env file could not be read: it must be UTF-8 text that the service may open."
    raise SystemExit(line)
