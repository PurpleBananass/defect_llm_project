from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

try:
    import openai
except ImportError:  # pragma: no cover - handled at runtime when client is constructed.
    openai = None


@dataclass
class LLMCallResult:
    output_text: str
    finish_reason: Optional[str]
    token_usage: Dict[str, Any]
    api_error: Optional[str]
    error_classification: Optional[str]
    is_complete_diff: bool
    raw_response: Optional[Dict[str, Any]]


def looks_like_unified_diff(text: str) -> bool:
    lines = [line.rstrip("\n") for line in text.splitlines()]
    has_hunk = any(line.startswith("@@") for line in lines)
    has_headers = any(line.startswith("--- ") for line in lines) and any(line.startswith("+++ ") for line in lines)
    has_git_header = any(line.startswith("diff --git ") for line in lines)
    has_fence = any(line.strip().startswith("```") for line in lines)
    return (has_headers or has_git_header) and has_hunk and not has_fence


def classify_api_error(exc: Exception) -> str:
    msg = str(exc).lower()
    if "connection" in msg or "timeout" in msg:
        return "transient_network"
    if "rate" in msg or "429" in msg:
        return "rate_limit"
    if "api key" in msg or "authentication" in msg:
        return "auth"
    return "unknown"


class LLMClient:
    def __init__(
        self,
        model: str = "qwen2.5-coder:7b",
        provider: str = "ollama",
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        request_timeout_sec: float = 90.0,
        temperature: float = 0.0,
        max_tokens: int = 8000,
        max_api_retries: int = 3,
        max_continuations: int = 2,
    ) -> None:
        if openai is None:
            raise RuntimeError("openai package is not installed")
        provider = provider.strip().lower()
        if provider not in {"openai", "ollama", "openai_compatible"}:
            raise RuntimeError(f"unsupported provider: {provider}")

        resolved_base_url = base_url
        resolved_api_key = api_key

        if provider == "openai":
            if not resolved_api_key:
                resolved_api_key = os.environ.get("OPENAI_API_KEY")
            if not resolved_api_key:
                raise RuntimeError("OPENAI_API_KEY is not set")
        elif provider == "ollama":
            if not resolved_base_url:
                resolved_base_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1")
            if not resolved_api_key:
                resolved_api_key = os.environ.get("OLLAMA_API_KEY", "ollama")
        else:
            if not resolved_base_url:
                resolved_base_url = os.environ.get("LLM_BASE_URL")
            if not resolved_base_url:
                raise RuntimeError("openai_compatible provider requires --llm-base-url or LLM_BASE_URL")
            if not resolved_api_key:
                resolved_api_key = os.environ.get("LLM_API_KEY", "dummy")

        client_kwargs: Dict[str, Any] = {"api_key": resolved_api_key}
        if resolved_base_url:
            client_kwargs["base_url"] = resolved_base_url

        self.client = openai.OpenAI(**client_kwargs)
        self.provider = provider
        self.request_timeout_sec = float(request_timeout_sec)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_api_retries = max_api_retries
        self.max_continuations = max_continuations

    def _single_completion(self, messages: List[Dict[str, str]]) -> Any:
        return self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            timeout=self.request_timeout_sec,
        )

    def generate_diff(self, prompt: str) -> LLMCallResult:
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": "Return only unified diff text and nothing else."},
            {"role": "user", "content": prompt},
        ]

        combined = ""
        final_finish_reason: Optional[str] = None
        usage: Dict[str, Any] = {}
        raw_response: Optional[Dict[str, Any]] = None

        for continuation_idx in range(self.max_continuations + 1):
            response = None
            last_exc: Optional[Exception] = None
            for retry_idx in range(self.max_api_retries):
                try:
                    response = self._single_completion(messages)
                    break
                except Exception as exc:  # noqa: BLE001
                    last_exc = exc
                    if retry_idx < self.max_api_retries - 1:
                        time.sleep(1.5 * (retry_idx + 1))

            if response is None:
                assert last_exc is not None
                return LLMCallResult(
                    output_text=combined,
                    finish_reason=final_finish_reason,
                    token_usage=usage,
                    api_error=str(last_exc),
                    error_classification=classify_api_error(last_exc),
                    is_complete_diff=False,
                    raw_response=raw_response,
                )

            content = response.choices[0].message.content or ""
            finish_reason = response.choices[0].finish_reason
            final_finish_reason = finish_reason

            response_usage = getattr(response, "usage", None)
            if response_usage is not None:
                usage = {
                    "prompt_tokens": getattr(response_usage, "prompt_tokens", None),
                    "completion_tokens": getattr(response_usage, "completion_tokens", None),
                    "total_tokens": getattr(response_usage, "total_tokens", None),
                }

            combined += content
            raw_response = response.model_dump()

            if looks_like_unified_diff(combined) and finish_reason != "length":
                return LLMCallResult(
                    output_text=combined,
                    finish_reason=finish_reason,
                    token_usage=usage,
                    api_error=None,
                    error_classification=None,
                    is_complete_diff=True,
                    raw_response=raw_response,
                )

            if continuation_idx == self.max_continuations:
                break

            messages.append({"role": "assistant", "content": content})
            messages.append(
                {
                    "role": "user",
                    "content": "Continue exactly where you stopped. Output only remaining unified diff lines.",
                }
            )

        return LLMCallResult(
            output_text=combined,
            finish_reason=final_finish_reason,
            token_usage=usage,
            api_error=None,
            error_classification=None,
            is_complete_diff=looks_like_unified_diff(combined),
            raw_response=raw_response,
        )

    def generate_text(self, prompt: str, system_prompt: str = "Return only the requested code text.") -> LLMCallResult:
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]

        response = None
        last_exc: Optional[Exception] = None
        for retry_idx in range(self.max_api_retries):
            try:
                response = self._single_completion(messages)
                break
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if retry_idx < self.max_api_retries - 1:
                    time.sleep(1.5 * (retry_idx + 1))

        if response is None:
            assert last_exc is not None
            return LLMCallResult(
                output_text="",
                finish_reason=None,
                token_usage={},
                api_error=str(last_exc),
                error_classification=classify_api_error(last_exc),
                is_complete_diff=False,
                raw_response=None,
            )

        content = response.choices[0].message.content or ""
        finish_reason = response.choices[0].finish_reason
        response_usage = getattr(response, "usage", None)
        usage = {}
        if response_usage is not None:
            usage = {
                "prompt_tokens": getattr(response_usage, "prompt_tokens", None),
                "completion_tokens": getattr(response_usage, "completion_tokens", None),
                "total_tokens": getattr(response_usage, "total_tokens", None),
            }

        return LLMCallResult(
            output_text=content,
            finish_reason=finish_reason,
            token_usage=usage,
            api_error=None,
            error_classification=None,
            is_complete_diff=False,
            raw_response=response.model_dump(),
        )
