"""LLM access layer.

Responsibilities
----------------
* Talk to any OpenAI-compatible endpoint (Groq, Gemini) through one SDK.
* Enforce JSON output and validate it against a Pydantic schema.
* Self-repair: if the reply is not valid JSON / not schema-valid, send the error
  back to the model and ask it to fix the output (bounded retries).
* Resilience: respect rate-limit ``retry-after`` hints, then fall back to the
  next configured provider.
* Observability: return a ``CallTrace`` (provider, latency, tokens, attempts).

The rest of the application depends only on the ``LLM`` protocol, so tests and
the offline demo can swap in ``ScriptedLLM`` with no network access.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from typing import Any, Protocol, TypeVar

import json_repair
from openai import BadRequestError, OpenAI, RateLimitError
from pydantic import BaseModel, ValidationError

from .config import ProviderConfig
from .logging_config import get_logger
from .prompts import REPAIR_INSTRUCTION
from .schemas import CallTrace

log = get_logger("llm")

T = TypeVar("T", bound=BaseModel)
Messages = list[dict[str, str]]


class LLMError(RuntimeError):
    """Raised when no provider could produce a valid response."""


class LLM(Protocol):
    def complete_json(
        self,
        stage: str,
        messages: Messages,
        schema: type[T],
        temperature: float = 0.3,
        max_tokens: int = 2000,
    ) -> tuple[T, CallTrace]: ...


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def extract_json(text: str) -> str:
    """Return the JSON object contained in ``text`` (tolerates code fences / prose)."""
    if not text:
        raise ValueError("empty response")
    cleaned = _FENCE.sub("", text.strip())
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object found in response")
    return cleaned[start : end + 1]


def parse_into(schema: type[T], text: str) -> T:
    """Parse and validate model output.

    Strict JSON is tried first. If the model made a small syntax slip (missing
    quote, trailing comma), ``json_repair`` fixes it locally - cheaper and faster
    than another LLM round-trip. Schema validation still runs on the result, so
    a repaired-but-incomplete object is rejected and triggers the repair prompt.
    """
    raw = extract_json(text)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        data = json_repair.loads(raw)
        if not isinstance(data, dict) or not data:
            raise ValueError("response is not a valid JSON object") from None
        log.info("Recovered malformed JSON locally with json_repair")
    return schema.model_validate(data)


def _short_error(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        first = exc.errors()[0]
        loc = ".".join(str(p) for p in first.get("loc", []))
        return f"schema validation failed at '{loc}': {first.get('msg')}"
    return str(exc)[:200]


def _retry_after_seconds(exc: RateLimitError, default: float = 6.0) -> float:
    try:
        header = exc.response.headers.get("retry-after")
        if header:
            return float(header)
    except Exception:  # pragma: no cover - defensive
        pass
    match = re.search(r"try again in ([\d.]+)s", str(exc))
    return float(match.group(1)) if match else default


# ---------------------------------------------------------------------------
# Real client
# ---------------------------------------------------------------------------


class LLMClient:
    MAX_ATTEMPTS_PER_PROVIDER = 3

    def __init__(
        self, providers: list[ProviderConfig], max_rate_limit_wait: float = 30.0, timeout: float = 90.0
    ):
        if not providers:
            raise LLMError("No LLM provider is configured. Add GROQ_API_KEY to your .env file.")
        self.providers = providers
        self.max_rate_limit_wait = max_rate_limit_wait
        self._clients = {
            p.name: OpenAI(api_key=p.api_key, base_url=p.base_url, timeout=timeout, max_retries=1)
            for p in providers
        }

    @staticmethod
    def _extra_params(provider: ProviderConfig) -> dict[str, Any]:
        if "gpt-oss" in provider.model:
            # gpt-oss models are reasoning models: low effort keeps latency and
            # token usage inside the free tier while staying accurate for this task.
            # Provider-side JSON mode is NOT used for gpt-oss: in testing it
            # corrupted long nested objects, while prompt-instructed JSON plus our
            # own parser/validator/repair loop was reliable.
            return {"reasoning_effort": "low"}
        return {"response_format": {"type": "json_object"}}

    def complete_json(
        self,
        stage: str,
        messages: Messages,
        schema: type[T],
        temperature: float = 0.3,
        max_tokens: int = 2000,
    ) -> tuple[T, CallTrace]:
        errors: list[str] = []
        for provider in self.providers:
            try:
                return self._call_provider(provider, stage, messages, schema, temperature, max_tokens)
            except Exception as exc:  # try the next provider
                log.warning("stage=%s provider=%s failed: %s", stage, provider.name, _short_error(exc))
                errors.append(f"{provider.name}: {_short_error(exc)}")
        raise LLMError(f"All providers failed for '{stage}'. " + " | ".join(errors))

    def _call_provider(
        self,
        provider: ProviderConfig,
        stage: str,
        messages: Messages,
        schema: type[T],
        temperature: float,
        max_tokens: int,
    ) -> tuple[T, CallTrace]:
        client = self._clients[provider.name]
        convo = list(messages)
        prompt_tokens = completion_tokens = 0
        started = time.perf_counter()
        last_error: Exception | None = None

        for attempt in range(1, self.MAX_ATTEMPTS_PER_PROVIDER + 1):
            try:
                response = client.chat.completions.create(
                    model=provider.model,
                    messages=convo,  # type: ignore[arg-type]
                    temperature=temperature,
                    max_tokens=max_tokens,
                    **self._extra_params(provider),
                )
            except RateLimitError as exc:
                wait = _retry_after_seconds(exc)
                last_error = exc
                if wait > self.max_rate_limit_wait or attempt == self.MAX_ATTEMPTS_PER_PROVIDER:
                    raise
                log.info("stage=%s provider=%s rate limited, waiting %.1fs", stage, provider.name, wait)
                time.sleep(wait + 0.5)
                continue
            except BadRequestError as exc:
                # Groq rejects replies that fail its own JSON check (json_validate_failed).
                last_error = exc
                if "json" not in str(exc).lower() or attempt == self.MAX_ATTEMPTS_PER_PROVIDER:
                    raise
                convo = list(messages) + [
                    {
                        "role": "user",
                        "content": REPAIR_INSTRUCTION.format(error="the output was not valid JSON"),
                    }
                ]
                continue
            # Connection errors, timeouts and other API errors propagate to
            # complete_json(), which moves on to the next provider.

            if response.usage:
                prompt_tokens += response.usage.prompt_tokens or 0
                completion_tokens += response.usage.completion_tokens or 0
            content = response.choices[0].message.content or ""

            try:
                parsed = parse_into(schema, content)
            except (ValueError, ValidationError) as exc:
                last_error = exc
                log.info(
                    "stage=%s provider=%s invalid output (attempt %d): %s",
                    stage,
                    provider.name,
                    attempt,
                    _short_error(exc),
                )
                convo = list(messages) + [
                    {"role": "assistant", "content": content[:3000]},
                    {"role": "user", "content": REPAIR_INSTRUCTION.format(error=_short_error(exc))},
                ]
                continue

            trace = CallTrace(
                stage=stage,
                provider=provider.name,
                model=provider.model,
                latency_s=round(time.perf_counter() - started, 2),
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                attempts=attempt,
            )
            log.info(
                "stage=%s provider=%s ok in %.2fs (%d+%d tokens, %d attempt(s))",
                stage,
                provider.name,
                trace.latency_s,
                prompt_tokens,
                completion_tokens,
                attempt,
            )
            return parsed, trace

        raise LLMError(
            f"{provider.name} did not return valid output: {_short_error(last_error or Exception('unknown'))}"
        )


# ---------------------------------------------------------------------------
# Offline client for tests and demo mode
# ---------------------------------------------------------------------------

Responder = dict[str, Any] | Callable[[Messages], dict[str, Any] | str]


class ScriptedLLM:
    """Returns pre-defined responses per stage. No network access.

    ``responses`` maps a stage name to either a dict (returned as JSON) or a
    callable receiving the messages. A *list* of responders is consumed in order,
    which lets tests simulate an invalid reply followed by a valid one.
    """

    def __init__(
        self, responses: dict[str, Responder | list[Responder]], provider_name: str = "Demo (offline)"
    ):
        self.responses = {k: (list(v) if isinstance(v, list) else v) for k, v in responses.items()}
        self.provider_name = provider_name
        self.calls: list[tuple[str, Messages]] = []

    def _next(self, stage: str, messages: Messages) -> str:
        if stage not in self.responses:
            raise LLMError(f"No scripted response for stage '{stage}'")
        responder = self.responses[stage]
        if isinstance(responder, list):
            responder = responder.pop(0) if len(responder) > 1 else responder[0]
        payload = responder(messages) if callable(responder) else responder
        return payload if isinstance(payload, str) else json.dumps(payload)

    def complete_json(
        self,
        stage: str,
        messages: Messages,
        schema: type[T],
        temperature: float = 0.3,
        max_tokens: int = 2000,
    ) -> tuple[T, CallTrace]:
        attempts = 0
        last: Exception | None = None
        for attempts in range(1, 4):  # noqa: B007
            self.calls.append((stage, messages))
            try:
                parsed = parse_into(schema, self._next(stage, messages))
                break
            except (ValueError, ValidationError) as exc:
                last = exc
        else:
            raise LLMError(f"Scripted response for '{stage}' invalid: {_short_error(last or Exception())}")
        return parsed, CallTrace(
            stage=stage, provider=self.provider_name, model="scripted", latency_s=0.0, attempts=attempts
        )
