"""Analysis API adapters. A request occurs only when complete is called."""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, field
from time import sleep
from urllib.parse import urlsplit

import httpx
from dotenv import dotenv_values
from openai import APIConnectionError, APIError, APIStatusError, APITimeoutError, OpenAI

from banking77.common import ROOT

DEFAULT_MODEL = "gpt-6-luna"
GEMINI_DEFAULT_MODEL = "gemini-4-hydrogen"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1"
GEMINI_503_WAITS = (1, 3)  # Seconds before each retry of a temporarily unavailable model.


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
    provider: str = "openai"


def load_api_settings(root=ROOT):
    try:
        values = {**dotenv_values(root / ".env", interpolate=False), **os.environ}
        # Match .env.example on first launch and preserve existing OpenAI setups.
        openai_only = values.get("OPENAI_API_KEY") and not values.get("GEMINI_API_KEY")
        default_provider = "openai" if openai_only else "gemini"
        provider = (values.get("LLM_PROVIDER") or default_provider).strip().lower()
        timeout = float(values.get("LLM_TIMEOUT_SECONDS") or "90")
        if provider == "gemini":
            key_name = "GEMINI_API_KEY"
            model = (values.get("GEMINI_MODEL") or GEMINI_DEFAULT_MODEL).strip()
            base_url = GEMINI_BASE_URL
        elif provider == "openai":
            key_name = "OPENAI_API_KEY"
            model = (values.get("OPENAI_MODEL") or DEFAULT_MODEL).strip()
            base_url = (values.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").strip()
        else:
            raise LLMError("INVALID_SETTINGS", "Set LLM_PROVIDER to gemini or openai.")
        key = (values.get(key_name) or "").strip()
        endpoint = urlsplit(base_url)
        port = endpoint.port
    except (OSError, ValueError) as error:
        raise LLMError("INVALID_SETTINGS", "Check the API settings and timeout in the local environment.") from error
    if not model or not math.isfinite(timeout) or timeout <= 0:
        raise LLMError("INVALID_SETTINGS", "Provide a model name and a positive API timeout.")
    if provider == "gemini" and not re.fullmatch(r"[a-z0-9][a-z0-9._-]*", model):
        raise LLMError("INVALID_SETTINGS", f"Set GEMINI_MODEL to a model ID such as {GEMINI_DEFAULT_MODEL}.")
    if (endpoint.scheme != "https" or not endpoint.hostname or endpoint.username is not None
            or endpoint.query or endpoint.fragment or port == 0):
        raise LLMError("INVALID_SETTINGS", "Provide an HTTPS API base URL without credentials, a query, or a fragment.")
    if not key:
        raise LLMError("API_KEY_MISSING", f"Set {key_name} in your local .env or environment to enable Ask.")
    return APISettings(model=model, base_url=base_url, timeout=timeout, api_key=key, provider=provider)


def create_client(settings):
    client_type = GeminiClient if settings.provider == "gemini" else OpenAIClient
    return client_type(settings)


@dataclass(frozen=True)
class ModelReply:
    message: dict
    finish_reason: str
    model: str | None = None
    usage: dict | None = None


def _status_error(status_code):
    if status_code == 429:
        return LLMError("API_RATE_LIMIT", "The API rate or quota limit was reached (HTTP 429).")
    messages = {
        400: "Check the API key, model and request format.",
        401: "Check the API key for the selected provider.",
        403: "The API key lacks access to the requested model or endpoint.",
        404: "Check the configured API model and endpoint.",
    }
    message = messages.get(status_code, "Check the API model and service availability.")
    return LLMError("API_STATUS", f"The API returned HTTP {status_code}. {message}")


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
            raise _status_error(error.status_code) from error
        except APIError as error:
            raise LLMError("API_ERROR", "The API could not complete the request.") from error
        except (AttributeError, TypeError, ValueError) as error:
            raise LLMError("MALFORMED_REPLY", "The API returned an unreadable chat completion.") from error


class GeminiClient:
    def __init__(self, settings, *, http_client=None):
        self.model = settings.model
        self._client = http_client if http_client is not None else httpx.Client(timeout=settings.timeout)
        self._url = f"{settings.base_url}/models/{settings.model}:generateContent"
        self._headers = {"x-goog-api-key": settings.api_key}

    def __enter__(self):
        return self

    def __exit__(self, *exception):
        self._client.close()

    def complete(self, messages, definitions):
        try:
            system, contents = self._history(messages)
            payload = {"contents": contents}
            if system:
                payload["systemInstruction"] = {"parts": system}
            if definitions:
                payload["tools"] = [{"functionDeclarations": [
                    {"name": definition["name"], "description": definition["description"],
                     "parametersJsonSchema": definition["parameters"]}
                    for definition in definitions
                ]}]
                payload["toolConfig"] = {"functionCallingConfig": {"mode": "AUTO"}}
            response = self._post(payload)
            response.raise_for_status()
            return self._reply(response.json(), len(messages))
        except httpx.TimeoutException as error:
            raise LLMError("API_TIMEOUT", "The API request timed out.") from error
        except httpx.RequestError as error:
            raise LLMError("API_CONNECTION", "The analysis API could not be reached.") from error
        except httpx.HTTPStatusError as error:
            raise _status_error(error.response.status_code) from error
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            raise LLMError("MALFORMED_REPLY", "Gemini returned an unreadable reply.") from error

    def _post(self, payload):
        """Send one request, retrying only HTTP 503. Quota and other errors return immediately."""
        for wait in GEMINI_503_WAITS:
            response = self._client.post(self._url, headers=self._headers, json=payload)
            if response.status_code != 503:
                return response
            sleep(wait)
        return self._client.post(self._url, headers=self._headers, json=payload)

    @staticmethod
    def _history(messages):
        system, contents = [], []
        calls_by_id = {}
        for message in messages:
            role = message["role"]
            if role == "system":
                system.append({"text": message["content"]})
            elif role == "user":
                contents.append({"role": "user", "parts": [{"text": message["content"]}]})
            elif role == "assistant":
                # Gemini requires each original part with its thoughtSignature intact.
                saved = message["gemini_content"]
                contents.append(saved)
                calls = (part["functionCall"] for part in saved["parts"] if "functionCall" in part)
                for call, original in zip(message.get("tool_calls", []), calls, strict=True):
                    calls_by_id[call["id"]] = original
            elif role == "tool":
                call = calls_by_id[message["tool_call_id"]]
                outcome = {"name": call["name"], "response": json.loads(message["content"])}
                if call.get("id"):
                    outcome["id"] = call["id"]
                contents.append({"role": "user", "parts": [{"functionResponse": outcome}]})
        return system, contents

    def _reply(self, payload, history_length):
        candidates = payload.get("candidates") or []
        if not candidates and (payload.get("promptFeedback") or {}).get("blockReason"):
            raise LLMError("INCOMPLETE_REPLY", "Gemini blocked this request.")
        if len(candidates) != 1:
            raise ValueError("Expected one Gemini candidate")
        candidate = candidates[0]
        content = {"role": "model", **(candidate.get("content") or {})}
        parts = content.get("parts", [])
        visible_text = "".join(part.get("text", "") for part in parts if not part.get("thought"))
        calls = []
        for index, part in enumerate(parts):
            if "functionCall" in part:
                call = part["functionCall"]
                arguments = json.dumps(call.get("args", {}), allow_nan=False)
                calls.append({
                    "id": call.get("id") or f"gemini-{history_length}-{index}",
                    "type": "function",
                    "function": {"name": call.get("name"), "arguments": arguments},
                })
        message = {"role": "assistant", "content": visible_text, "gemini_content": content, "tool_calls": calls}
        reason = (candidate.get("finishReason") or "incomplete").lower()
        if reason == "stop" and calls:
            reason = "tool_calls"
        usage = payload.get("usageMetadata") or {}
        completion = usage.get("candidatesTokenCount")
        if completion is not None:
            completion += usage.get("thoughtsTokenCount", 0)
        return ModelReply(message, reason, payload.get("modelVersion") or self.model, {
            "prompt_tokens": usage.get("promptTokenCount"), "completion_tokens": completion,
            "total_tokens": usage.get("totalTokenCount"),
        })
