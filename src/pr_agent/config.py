"""Environment-backed configuration using Pydantic BaseSettings."""

from __future__ import annotations

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for the PR review agent."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-3.5-flash-lite", alias="GEMINI_MODEL")
    github_token: str = Field(default="", alias="GITHUB_TOKEN")
    max_files_per_pr: int = Field(default=15, ge=1, alias="MAX_FILES_PER_PR")
    max_patch_chars: int = Field(default=12000, ge=200, alias="MAX_PATCH_CHARS")
    dry_run: bool = Field(default=False, alias="DRY_RUN")
    enable_test_repair: bool = Field(default=False, alias="ENABLE_TEST_REPAIR")


def get_settings() -> Settings:
    """Load `.env` if present and return current Settings."""
    load_dotenv(override=False)
    return Settings()
