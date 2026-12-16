"""Minimal chat-completions boundary shared by the lead and comparison calls."""

import json
from dataclasses import dataclass, field
from time import perf_counter
from typing import Protocol

from openai import OpenAI

from app.config import settings
from app.schemas import LLMUsage


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict | str

    def as_message(self) -> dict:
        args = self.arguments
        return {
            "type": "function",
            "id": self.id,
            "function": {
                "name": self.name,
                "arguments": args
                if isinstance(args, str)
                else json.dumps(args, ensure_ascii=False),
            },
        }


@dataclass
class LLMResponse:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: LLMUsage = field(default_factory=LLMUsage)
    reasoning_content: str | None = None

    def as_message(self) -> dict:
        message = {"role": "assistant", "content": self.content}
        if self.tool_calls:
            message["tool_calls"] = [call.as_message() for call in self.tool_calls]
        if self.reasoning_content:
            message["reasoning_content"] = self.reasoning_content
        return message


class LLMClient(Protocol):
    def chat(
        self,
        messages: list[dict],
        tools=None,
        response_format=None,
        *,
        max_tokens: int | None = None,
    ) -> LLMResponse: ...


class DeepSeekClient:
    def __init__(
        self,
        api_key: str = settings.deepseek_api_key,
        base_url: str = settings.deepseek_base_url,
        model: str = settings.deepseek_model,
        *,
        timeout: float = 45.0,
        max_retries: int = 2,
        default_max_tokens: int = 2048,
    ):
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            max_retries=max_retries,
        )
        self.model = model
        self.default_max_tokens = default_max_tokens

    def chat(
        self,
        messages: list[dict],
        tools=None,
        response_format=None,
        *,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        options: dict = {}
        if tools is not None:
            options["tools"] = tools
        if response_format is not None:
            options["response_format"] = response_format
        effective_max = self.default_max_tokens if max_tokens is None else max_tokens
        if effective_max is not None and effective_max > 0:
            options["max_tokens"] = effective_max
        start = perf_counter()
        result = self.client.chat.completions.create(model=self.model, messages=messages, **options)
        usage = LLMUsage(latency_ms=round((perf_counter() - start) * 1000))
        if stats := result.usage:
            usage.prompt_tokens = stats.prompt_tokens
            usage.completion_tokens = stats.completion_tokens
            hits = getattr(stats, "prompt_cache_hit_tokens", None)
            if hits is None:
                details = getattr(stats, "prompt_tokens_details", None)
                hits = getattr(details, "cached_tokens", None)
            usage.cached_tokens = hits or 0

        message = result.choices[0].message
        calls = []
        for call in message.tool_calls or []:
            raw = call.function.arguments
            try:
                args = json.loads(raw)
            except json.JSONDecodeError:
                args = None
            # Keep malformed payloads for a tool-role error and a repair turn.
            calls.append(
                ToolCall(call.id, call.function.name, args if isinstance(args, dict) else raw)
            )
        return LLMResponse(
            message.content or "", calls, usage, getattr(message, "reasoning_content", None)
        )
