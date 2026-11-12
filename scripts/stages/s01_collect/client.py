"""Stage 1 provider clients normalize requests, replies, and retry behavior."""

from __future__ import annotations

from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
import math
import time
from typing import Any

PROVIDERS = ("openai", "claude", "gemini")
OPENAI_APIS = ("chat", "responses")
PROVIDER_DEFAULTS = {
    "openai": ("OPENAI_API_KEY", "OPENAI_MODEL", "OPENAI_BASE_URL", "https://api.openai.com/v1"),
    "claude": ("ANTHROPIC_API_KEY", "ANTHROPIC_MODEL", "ANTHROPIC_BASE_URL", "https://api.anthropic.com"),
    "gemini": ("GEMINI_API_KEY", "GEMINI_MODEL", "GEMINI_BASE_URL", "https://generativelanguage.googleapis.com"),
}
_DEFAULT = object()


def validate_provider_settings(provider, temperature, top_p, token_parameter, model_seed, openai_api="chat"):
    """Reject request settings unsupported by the selected provider."""
    if provider not in PROVIDERS:
        raise ValueError(f"Unknown provider {provider!r}; choose from {', '.join(PROVIDERS)}")
    if openai_api not in OPENAI_APIS:
        raise ValueError(f"openai_api must be one of {', '.join(OPENAI_APIS)}")
    if provider != "openai" and openai_api != "chat":
        raise ValueError("openai_api='responses' is only available for the openai provider")
    if openai_api == "responses" and model_seed is not None:
        raise ValueError("The OpenAI Responses API does not accept a seed; omit --model-seed")
    if provider != "openai" and token_parameter != "max_tokens":
        raise ValueError("max_completion_tokens is an OpenAI-only token parameter")
    if provider == "claude":
        if model_seed is not None:
            raise ValueError("Claude does not support model_seed; omit --model-seed")
        if temperature is not None and temperature > 1:
            raise ValueError("Claude temperature must be between 0 and 1, or none")
        if temperature is not None and top_p is not None:
            raise ValueError("For Claude, set temperature or top_p, not both; use --top-p none or --temperature none")


class ModelClient:
    """Reuse one connection pool for a run and return failures as result records.

    ``max_retries=3`` means one initial request followed by at most three retries.
    The SDK's own retries are disabled, so attempts are counted exactly once.
    ``response_time`` includes retries and backoff; ``timestamp`` is the UTC start.
    Use ``with ModelClient(...) as client:`` or call ``close()`` after the run.

    The optional ``client`` argument injects a fake client for offline tests.
    """

    def __init__(
        self,
        api_key: str,
        api_base: str | None = None,
        model: str = "",
        temperature: float | None = 1.0,
        top_p: float | None | object = _DEFAULT,
        max_tokens: int = 800,
        timeout: float = 60,
        max_retries: int = 3,
        retry_delay: float = 1,
        token_parameter: str = "max_tokens",
        model_seed: int | None = None,
        client: Any = None,
        provider: str = "openai",
        openai_api: str = "chat",
    ) -> None:
        """Validate settings and construct or accept the provider SDK client."""
        if top_p is _DEFAULT:
            top_p = 1.0 if provider == "openai" else None
        validate_provider_settings(provider, temperature, top_p, token_parameter, model_seed, openai_api)
        if not model.strip():
            raise ValueError("model cannot be blank")
        for name, value, upper in (("temperature", temperature, 2), ("top_p", top_p, 1)):
            if value is not None and (not math.isfinite(value) or not 0 <= value <= upper):
                raise ValueError(f"{name} must be between 0 and {upper}, or None")
        if max_retries < 0 or not isinstance(max_retries, int):
            raise ValueError("max_retries must be a nonnegative integer")
        if not math.isfinite(retry_delay) or retry_delay < 0:
            raise ValueError("retry_delay must be finite and nonnegative")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be finite and positive")
        if not isinstance(max_tokens, int) or max_tokens <= 0:
            raise ValueError("max_tokens must be a positive integer")
        if token_parameter not in ("max_tokens", "max_completion_tokens"):
            raise ValueError("token_parameter must be max_tokens or max_completion_tokens")

        self._api_key = api_key
        self.provider = provider
        self.openai_api = openai_api
        self.model = model
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.token_parameter = token_parameter
        self.model_seed = model_seed
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self._connection_errors: tuple[type[Exception], ...] = (ConnectionError, TimeoutError)

        if client is None:
            # Import only for real requests: --help, dry runs and offline tests do
            # not require the SDK to be installed.
            try:
                import httpx
                self._connection_errors += (httpx.TransportError,)
                api_base = api_base or PROVIDER_DEFAULTS[provider][3]
                if provider == "openai":
                    from openai import APIConnectionError, APITimeoutError, OpenAI
                    self._connection_errors += (APIConnectionError, APITimeoutError)
                    client = OpenAI(api_key=api_key, base_url=api_base, timeout=timeout, max_retries=0)
                elif provider == "claude":
                    from anthropic import APIConnectionError, APITimeoutError, Anthropic
                    self._connection_errors += (APIConnectionError, APITimeoutError)
                    client = Anthropic(api_key=api_key, base_url=api_base, timeout=timeout, max_retries=0)
                else:
                    from google import genai
                    client = genai.Client(api_key=api_key, vertexai=False, http_options={
                        "base_url": api_base,
                        "timeout": max(1, math.ceil(timeout * 1000)),
                        "retry_options": {"attempts": 1},
                    })
            except ImportError as error:
                raise ImportError(
                    "Install dependencies first: python -m pip install -r requirements.txt"
                ) from error
        self._client = client

    def _is_retryable(self, error: Exception) -> bool:
        """Retry transient failures, but stop on bad credentials or requests."""
        status = getattr(error, "status_code", None)
        if status is None:
            status = getattr(error, "code", None)  # google.genai.errors.APIError
        if isinstance(status, int):
            return status in (408, 409, 429) or 500 <= status <= 599
        return isinstance(error, self._connection_errors)

    def _error_text(self, error: Exception) -> str:
        """Format an exception while removing the configured API key."""
        message = f"{type(error).__name__}: {error}"
        if self._api_key:
            message = message.replace(self._api_key, "[REDACTED]")
        return message

    def query(self, prompt: str) -> dict[str, Any]:
        """Route a prompt to this client's provider and return a common record."""
        return getattr(self, f"query_{self.provider}")(prompt)

    def query_openai(self, prompt: str) -> dict[str, Any]:
        """Call OpenAI Chat Completions (including compatible endpoints)."""
        self._require_provider("openai")
        if self.openai_api == "responses":
            return self.query_openai_responses(prompt)
        request = {"model": self.model, "messages": [{"role": "user", "content": prompt}],
                   self.token_parameter: self.max_tokens, **self._sampling()}
        if self.model_seed is not None:
            request["seed"] = self.model_seed
        return self._query(lambda: self._client.chat.completions.create(**request))

    def query_openai_responses(self, prompt: str) -> dict[str, Any]:
        """Call the OpenAI Responses API, required by models without chat support (e.g. *-pro).

        The output cap is always sent as ``max_output_tokens`` (it includes
        reasoning tokens); ``token_parameter`` only applies to Chat Completions.
        Responses are not stored server-side.
        """
        self._require_provider("openai")
        request = {"model": self.model, "input": [{"role": "user", "content": prompt}],
                   "max_output_tokens": self.max_tokens, "store": False, **self._sampling()}
        return self._query(lambda: self._client.responses.create(**request))

    def query_claude(self, prompt: str) -> dict[str, Any]:
        """Call Claude's native Messages API."""
        self._require_provider("claude")
        return self._query(lambda: self._client.messages.create(
            model=self.model, messages=[{"role": "user", "content": prompt}],
            max_tokens=self.max_tokens, **self._sampling(),
        ))

    def query_gemini(self, prompt: str) -> dict[str, Any]:
        """Call the Gemini Developer API through the Google Gen AI SDK."""
        self._require_provider("gemini")
        config = {"max_output_tokens": self.max_tokens, **self._sampling()}
        if self.model_seed is not None:
            config["seed"] = self.model_seed
        return self._query(lambda: self._client.models.generate_content(
            model=self.model, contents=prompt, config=config,
        ))

    def _require_provider(self, provider):
        """Guard provider-specific query methods against accidental misuse."""
        if self.provider != provider:
            raise ValueError(f"query_{provider} requires a {provider} client")

    def _sampling(self):
        """Return only explicitly enabled sampling parameters."""
        return {key: value for key, value in (("temperature", self.temperature), ("top_p", self.top_p))
                if value is not None}

    def _normalize(self, raw: dict) -> dict:
        """Keep reasoning/tool blocks out of the answer; keep them in raw_response."""
        usage = raw.get("usage") or {}
        response_id = raw.get("id")
        if self.provider == "openai" and self.openai_api == "responses":
            # Only assistant message text counts as the answer; reasoning items stay in raw_response.
            text = "".join(part.get("text") or "" for item in raw.get("output") or []
                           if item.get("type") == "message"
                           for part in item.get("content") or [] if part.get("type") == "output_text")
            input_tokens, output_tokens = usage.get("input_tokens"), usage.get("output_tokens")
            total_tokens = usage.get("total_tokens")
        elif self.provider == "openai":
            text = raw["choices"][0]["message"].get("content")
            input_tokens, output_tokens = usage.get("prompt_tokens"), usage.get("completion_tokens")
            total_tokens = usage.get("total_tokens")
        elif self.provider == "claude":
            text = "".join(block["text"] for block in raw["content"] if block.get("type") == "text")
            input_tokens = usage.get("input_tokens")
            if input_tokens is not None:
                input_tokens += (usage.get("cache_creation_input_tokens") or 0) + (usage.get("cache_read_input_tokens") or 0)
            output_tokens, total_tokens = usage.get("output_tokens"), None
        else:
            candidates = raw.get("candidates") or []
            content = (candidates[0].get("content") or {}) if candidates else {}
            text = "".join(part["text"] for part in content.get("parts") or []
                           if part.get("text") is not None and not part.get("thought"))
            usage = raw.get("usage_metadata") or raw.get("usageMetadata") or {}
            input_tokens = usage.get("prompt_token_count", usage.get("promptTokenCount"))
            output_tokens = usage.get("candidates_token_count", usage.get("candidatesTokenCount"))
            thoughts = usage.get("thoughts_token_count", usage.get("thoughtsTokenCount"))
            if thoughts is not None:
                output_tokens = (output_tokens or 0) + thoughts
            total_tokens = usage.get("total_token_count", usage.get("totalTokenCount"))
            response_id = raw.get("response_id", raw.get("responseId"))
        if text is not None and not isinstance(text, str):
            raise ValueError("API message content must be text or null")
        if total_tokens is None and input_tokens is not None and output_tokens is not None:
            total_tokens = input_tokens + output_tokens
        return {"response_text": text or "", "response_id": response_id, "usage": {
            "prompt_tokens": input_tokens, "completion_tokens": output_tokens, "total_tokens": total_tokens,
        }}

    def _query(self, send) -> dict[str, Any]:
        """Send a completed prompt and preserve the complete JSON response.

        Request and response-shape errors are recorded in ``query_error``. An
        empty or refused text answer stays empty for the parser to flag later.
        KeyboardInterrupt and other BaseExceptions still stop the experiment.
        """
        result: dict[str, Any] = {
            "response_text": "",
            "response_time": 0.0,
            "query_error": "",
            "attempts": 0,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "provider": self.provider,
            "model": self.model,
            "response_id": None,
            "usage": {"prompt_tokens": None, "completion_tokens": None, "total_tokens": None},
        }
        started = time.perf_counter()

        for attempt in range(1, self.max_retries + 2):
            result["attempts"] = attempt
            try:
                response = send()
            except Exception as error:
                result["query_error"] = self._error_text(error)
                if attempt > self.max_retries or not self._is_retryable(error):
                    break
                time.sleep(self.retry_delay * (2 ** (attempt - 1)))
                continue

            # Do not retry a successful request just because its body is odd:
            # preserve that response so the failure can be inspected later.
            result["query_error"] = ""
            try:
                raw = response if isinstance(response, dict) else response.model_dump(mode="json")
                result["raw_response"] = raw
                if not isinstance(raw, dict):
                    raise ValueError("API response must be a JSON object")
                result.update(self._normalize(raw))
            except Exception as error:
                result["query_error"] = self._error_text(error)
            break

        result["response_time"] = time.perf_counter() - started
        return result

    def close(self) -> None:
        """Release the SDK's HTTP connections."""
        self._client.close()

    def __enter__(self) -> ModelClient:
        """Return this reusable client when entering a context manager."""
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        """Close provider connections when leaving a context manager."""
        self.close()


def query_models(prompt: str, clients: dict[str, ModelClient], max_workers: int = 3) -> dict[str, dict]:
    """Query named clients concurrently; preserve labels/order and leave clients open.

    The caller owns the clients. Each failed API request becomes its own error
    record, so a provider outage does not discard other models' answers.
    """
    if max_workers < 1:
        raise ValueError("max_workers must be positive")
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {name: pool.submit(client.query, prompt) for name, client in clients.items()}
        return {name: future.result() for name, future in futures.items()}
