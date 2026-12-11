# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Streaming HTTP completions with retries and server-exact context sizing."""

import asyncio
import json
import logging
import os
from collections.abc import AsyncIterator
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import aiohttp

from .server_context import ServerContextLimit, parse_context_rejection

logger = logging.getLogger(__name__)


async def _stream_lines(response: aiohttp.ClientResponse) -> AsyncIterator[bytes]:
    """Allow large tool argument deltas without aiohttp's readline size limit."""
    pending = b""
    async for block in response.content.iter_any():
        lines = (pending + block).split(b"\n")
        pending = lines.pop()
        for line in lines:
            yield line
    if pending:
        yield pending


async def _stream_events(response: aiohttp.ClientResponse) -> AsyncIterator[str]:
    """Read SSE events, including comments and multiline data fields."""
    data: list[str] = []
    async for raw_line in _stream_lines(response):
        line = raw_line.decode("utf-8").rstrip("\r\n")
        if not line:
            if data:
                yield "\n".join(data)
                data = []
        elif line.startswith("data:"):
            data.append(line[5:].removeprefix(" "))
    if data:
        yield "\n".join(data)


async def _read_completion_stream(response: aiohttp.ClientResponse) -> dict[str, Any]:
    """Assemble deltas into the completion shape consumed by the agent."""
    result: dict[str, Any] = {"object": "chat.completion"}
    choices: dict[int, dict[str, Any]] = {}
    async for event in _stream_events(response):
        if event == "[DONE]":
            if not choices or any(c["finish_reason"] is None for c in choices.values()):
                raise aiohttp.ClientPayloadError(
                    "Completion stream ended before all choices finished"
                )
            usage = result.get("usage")
            if not isinstance(usage, dict) or any(
                type(usage.get(key)) is not int or usage[key] < 0
                for key in ("prompt_tokens", "completion_tokens")
            ):
                raise ValueError(
                    "Completion stream omitted token usage despite include_usage=true"
                )
            for choice in choices.values():
                message = choice["message"]
                if "tool_calls" in message:
                    calls = message["tool_calls"]
                    message["tool_calls"] = [calls[index] for index in sorted(calls)]
            result["choices"] = [choices[index] for index in sorted(choices)]
            return result

        chunk = json.loads(event)
        if "error" in chunk:
            raise RuntimeError(f"Model streaming error: {str(chunk['error'])[:4096]}")
        for key, value in chunk.items():
            if key not in ("choices", "object") and value is not None:
                result[key] = value
        for delta_choice in chunk.get("choices", []):
            index = delta_choice["index"]
            choice = choices.setdefault(
                index,
                {
                    "index": index,
                    "message": {"role": "assistant", "content": None},
                    "finish_reason": None,
                    "logprobs": None,
                },
            )
            if delta_choice.get("finish_reason") is not None:
                choice["finish_reason"] = delta_choice["finish_reason"]
            if delta_choice.get("logprobs") is not None:
                logprobs = choice["logprobs"]
                if logprobs is None:
                    logprobs = choice["logprobs"] = {}
                for key, values in delta_choice["logprobs"].items():
                    if values is not None:
                        logprobs.setdefault(key, []).extend(values)
            message = choice["message"]
            for key, value in (delta_choice.get("delta") or {}).items():
                if value is None:
                    continue
                if key == "tool_calls":
                    calls = message.setdefault("tool_calls", {})
                    for part in value:
                        call = calls.setdefault(
                            part["index"],
                            {
                                "id": "",
                                "type": "function",
                                "function": {"name": "", "arguments": ""},
                            },
                        )
                        for field in ("id", "type"):
                            if part.get(field):
                                call[field] = part[field]
                        for field, fragment in (part.get("function") or {}).items():
                            if fragment is not None:
                                call["function"][field] = (
                                    call["function"].get(field, "") + fragment
                                )
                elif key in ("content", "reasoning", "reasoning_content", "refusal"):
                    message[key] = (message.get(key) or "") + value
                elif key == "function_call":
                    function = message.setdefault(key, {})
                    for field, fragment in value.items():
                        if fragment is not None:
                            function[field] = function.get(field, "") + fragment
                else:
                    message[key] = value
    # A clean TCP EOF can still truncate an SSE response. Never execute partial tools.
    raise aiohttp.ClientPayloadError("Completion stream closed before [DONE]")


async def _raise_for_status(response: aiohttp.ClientResponse) -> None:
    """Include the server's diagnostic text in HTTP errors."""
    if response.status >= 400:
        body = await response.text(errors="replace")
        raise aiohttp.ClientResponseError(
            response.request_info,
            response.history,
            status=response.status,
            message=f"{response.reason}: {body[:4096]}",
            headers=response.headers,
        )


async def request_completion(
    session: aiohttp.ClientSession,
    endpoint: str,
    payload: dict[str, Any],
    headers: dict[str, str] | None = None,
    *,
    server_context_budget: bool = False,
    max_attempts: int = 6,
) -> dict[str, Any]:
    """Stream a completion, replaying transient failures with bounded backoff.

    Retries discard partial deltas and reuse the payload, seed, and request ID.
    No partial response is returned to the caller or executed as a tool call.
    The caller's session controls connection and stream inactivity timeouts.
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")
    request_headers = dict(headers or {})
    api_key = os.environ.get("VLLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if api_key and not any(name.lower() == "authorization" for name in request_headers):
        request_headers["Authorization"] = f"Bearer {api_key}"
    request_payload = {
        **payload,
        "stream": True,
        "stream_options": {
            **(payload.get("stream_options") or {}),
            "include_usage": True,
        },
    }
    for attempt in range(max_attempts):
        try:
            async with session.post(
                endpoint, json=request_payload, headers=request_headers
            ) as response:
                if server_context_budget and response.status == 400:
                    try:
                        rejection = parse_context_rejection(
                            await response.json(content_type=None)
                        )
                    except json.JSONDecodeError:
                        rejection = None
                    if rejection is not None:
                        if rejection.exact:
                            raise rejection
                        # vLLM may report only max_input+1 after truncating its
                        # rejection count. Count on that service only when a
                        # generation request does not fit, without sampling.
                        parts = urlsplit(endpoint)
                        path = (
                            parts.path.removesuffix("/v1/chat/completions")
                            + "/tokenize"
                        )
                        tokenizer_endpoint = urlunsplit(
                            (parts.scheme, parts.netloc, path, "", "")
                        )
                        token_request = {
                            k: payload[k]
                            for k in (
                                "model",
                                "messages",
                                "tools",
                                "chat_template_kwargs",
                            )
                            if k in payload
                        }
                        # ChatCompletionRequest normalizes this alias, but the
                        # vLLM 0.29 tokenize endpoint does not. Preserve the same
                        # reasoning tokens without mutating the sampled history.
                        if "messages" in token_request:
                            token_request["messages"] = [
                                dict(message, reasoning=message["reasoning_content"])
                                if message.get("reasoning") is None
                                and message.get("reasoning_content") is not None
                                else message
                                for message in token_request["messages"]
                            ]
                        async with session.post(
                            tokenizer_endpoint,
                            json=token_request,
                            headers=request_headers,
                        ) as counted:
                            body = await counted.json(content_type=None)
                            if counted.status == 400:
                                limit = parse_context_rejection(body)
                                if (
                                    limit is not None
                                    and limit.prompt_tokens >= limit.context_tokens
                                ):
                                    raise limit
                            await _raise_for_status(counted)
                            count, maximum = body["count"], body["max_model_len"]
                            if (
                                type(count) is not int
                                or type(maximum) is not int
                                or count < 0
                                or maximum <= 0
                            ):
                                raise ValueError(
                                    "Invalid vLLM tokenizer context receipt"
                                )
                            raise ServerContextLimit(count, maximum)
                await _raise_for_status(response)
                if response.content_type == "text/event-stream":
                    return await _read_completion_stream(response)
                # Some compatible endpoints ignore stream=true and return JSON.
                return await response.json()
        except aiohttp.ClientResponseError as error:
            if (
                error.status not in (429, 500, 502, 503, 504)
                or attempt + 1 == max_attempts
            ):
                raise
            reason = f"HTTP {error.status}"
        except (
            aiohttp.ClientConnectionError,
            aiohttp.ClientPayloadError,
            TimeoutError,
        ) as error:
            if attempt + 1 == max_attempts:
                if isinstance(error, TimeoutError):
                    raise TimeoutError("model_request_timeout") from error
                raise
            reason = type(error).__name__
        delay = min(2**attempt, 16)
        logger.warning(
            "Model request attempt %d/%d failed (%s); retrying in %ds",
            attempt + 1,
            max_attempts,
            reason,
            delay,
        )
        await asyncio.sleep(delay)
