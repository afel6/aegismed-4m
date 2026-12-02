"""Settings of the service, read from the environment and the `.env` file of the working folder."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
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
    NIM_CHAT_MODEL: str = "meta/llama-3.3-70b-instruct"
    NIM_VISION_MODEL: str = "meta/llama-3.2-11b-vision-instruct"
    OLLAMA_BASE_URL: str = "http://127.0.0.1:11434/v1"
    OLLAMA_CHAT_MODEL: str = "qwen2.5:3b"
    # The app role's url; it can hold a password, so it is left out of every text form.
    POSTGRES_URL: str = Field(default="postgresql://aegis_app@127.0.0.1:5432/aegismed", repr=False)
    QDRANT_URL: str = "http://127.0.0.1:6333"
    MODELS_DIR: Path = Path("models")
    TRIPLES_PATH: Path = Path("data/med_triples.parquet")


@lru_cache
def get_settings() -> Settings:
    """The service's settings, read once."""
    return Settings()
