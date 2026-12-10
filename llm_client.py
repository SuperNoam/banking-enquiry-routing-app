"""OpenAI Chat Completions adapter. A request occurs only when complete is called."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from dotenv import dotenv_values
from openai import APIConnectionError, APIError, APIStatusError, APITimeoutError, OpenAI

from common import ROOT

DEFAULT_MODEL = "gpt-6-luna"


class LLMError(RuntimeError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class APISettings:
    model: str
    base_url: str
    timeout: float
    api_key: str = field(repr=False)


def load_api_settings(root=ROOT):
    try:
        values = {**dotenv_values(root / ".env", interpolate=False), **os.environ}
        provider = (values.get("LLM_PROVIDER") or "openai").strip().lower()
        key = (values.get("OPENAI_API_KEY") or "").strip()
        model = (values.get("OPENAI_MODEL") or DEFAULT_MODEL).strip()
        base_url = (values.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").strip()
        endpoint = urlsplit(base_url)
        port = endpoint.port
        timeout = float(values.get("LLM_TIMEOUT_SECONDS") or "90")
    except (OSError, ValueError) as error:
        raise LLMError("INVALID_SETTINGS", "Check the API settings and timeout in the local environment.") from error
    if provider != "openai":
        raise LLMError("INVALID_SETTINGS", "Set LLM_PROVIDER to openai for the API analysis agent.")
    if not model or not math.isfinite(timeout) or timeout <= 0:
        raise LLMError("INVALID_SETTINGS", "Provide a model name and a positive API timeout.")
    if (endpoint.scheme != "https" or not endpoint.hostname or endpoint.username is not None
            or endpoint.query or endpoint.fragment or port == 0):
        raise LLMError("INVALID_SETTINGS", "Provide an HTTPS API base URL without credentials, a query, or a fragment.")
    if not key:
        raise LLMError("API_KEY_MISSING", "Set OPENAI_API_KEY in your local .env or environment to enable Ask.")
    return APISettings(model=model, base_url=base_url, timeout=timeout, api_key=key)


@dataclass(frozen=True)
class ModelReply:
    message: dict
    finish_reason: str
    model: str | None = None
    usage: dict | None = None


class OpenAIClient:
    def __init__(self, settings, *, http_client=None):
        self.model = settings.model
        self._client = OpenAI(api_key=settings.api_key, base_url=settings.base_url, timeout=settings.timeout,
                              max_retries=0, http_client=http_client)

    def __enter__(self):
        return self

    def __exit__(self, *exception):
        self._client.close()

    def complete(self, messages, definitions):
        tools = [{"type": "function", "function": definition} for definition in definitions]
        # Luna supports Chat Completions tool calls with reasoning disabled.
        options = {"reasoning_effort": "none"} if self.model == DEFAULT_MODEL else {}
        try:
            response = self._client.chat.completions.create(
                model=self.model, messages=messages, tools=tools, tool_choice="auto",
                parallel_tool_calls=False, store=False, n=1, **options,
            )
            if len(response.choices) != 1:
                raise ValueError("Expected one chat-completion choice")
            choice = response.choices[0]
            usage = response.usage
            return ModelReply(
                choice.message.model_dump(exclude_none=True), choice.finish_reason, response.model,
                usage={field: getattr(usage, field, None) for field in (
                    "prompt_tokens", "completion_tokens", "total_tokens")},
            )
        except APITimeoutError as error:
            raise LLMError("API_TIMEOUT", "The API request timed out.") from error
        except APIConnectionError as error:
            raise LLMError("API_CONNECTION", "The analysis API could not be reached.") from error
        except APIStatusError as error:
            messages = {
                401: "Check the API key for the selected provider.",
                403: "The API key lacks access to the requested model or endpoint.",
                404: "Check the configured API model and endpoint.",
                429: "The API rate or quota limit was reached.",
            }
            message = messages.get(error.status_code, "Check the API model and service availability.")
            raise LLMError("API_STATUS", f"The API returned HTTP {error.status_code}. {message}") from error
        except APIError as error:
            raise LLMError("API_ERROR", "The API could not complete the request.") from error
        except (AttributeError, TypeError, ValueError) as error:
            raise LLMError("MALFORMED_REPLY", "The API returned an unreadable chat completion.") from error
