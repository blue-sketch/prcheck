"""Google GenAI SDK structured-output client with exponential backoff retries."""

from __future__ import annotations

import logging
import time
from typing import TypeVar

from google import genai
from google.genai import types
from google.genai.errors import APIError
from pydantic import BaseModel, ValidationError

from pr_agent.config import Settings, get_settings

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

MAX_ATTEMPTS = 3
BASE_BACKOFF_SECONDS = 1.0
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


def _is_retryable_error(exc: Exception) -> bool:
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    if isinstance(exc, APIError):
        code = getattr(exc, "code", None)
        return code is None or code in RETRYABLE_STATUS_CODES
    return False


def generate_structured(
    system_prompt: str,
    user_prompt: str,
    response_model: type[T],
    settings: Settings | None = None,
) -> T:
    """Invoke Gemini via `google-genai` and parse JSON directly into a Pydantic v2 model."""
    cfg = settings or get_settings()
    if not cfg.gemini_api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is missing. Set GEMINI_API_KEY in your environment or .env file."
        )

    client = genai.Client(api_key=cfg.gemini_api_key)
    gen_config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        response_mime_type="application/json",
        response_schema=response_model,
        temperature=0.1,
    )

    last_error: Exception | None = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = client.models.generate_content(
                model=cfg.gemini_model,
                contents=user_prompt,
                config=gen_config,
            )
            raw_text = response.text
            if not raw_text:
                raise ValueError("Gemini returned an empty response payload.")
            return response_model.model_validate_json(raw_text)
        except ValidationError as exc:
            raise ValueError(
                f"Gemini response did not match schema {response_model.__name__}: {exc}"
            ) from exc
        except Exception as exc:
            last_error = exc
            if attempt >= MAX_ATTEMPTS or not _is_retryable_error(exc):
                raise RuntimeError(
                    f"Gemini structured generation failed on attempt {attempt}/{MAX_ATTEMPTS}: "
                    f"{exc}"
                ) from exc
            delay = BASE_BACKOFF_SECONDS * (2 ** (attempt - 1))
            logger.warning(
                "Transient Gemini error (attempt %d/%d): %s. Retrying in %.1fs...",
                attempt,
                MAX_ATTEMPTS,
                exc,
                delay,
            )
            time.sleep(delay)

    raise RuntimeError(f"Gemini structured generation failed: {last_error}")
