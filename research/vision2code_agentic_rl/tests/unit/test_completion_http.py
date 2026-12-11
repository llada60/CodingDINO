# SPDX-License-Identifier: Apache-2.0
"""Exercise streaming completions, transport retries, auth, and context counts."""

import asyncio
import copy
import json
import os
import unittest
from typing import Any
from unittest.mock import AsyncMock, call, patch

import aiohttp
from aiohttp import web
from vision2code_agentic_rl.harness.common.completion_http import request_completion
from vision2code_agentic_rl.harness.common.server_context import ServerContextLimit


class CompletionAuth(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.observed = []
        self.reject_context = False

        async def handler(request):
            self.observed.append(
                (
                    request.path,
                    request.headers.get("Authorization"),
                    request.headers.get("X-Trajectory-ID"),
                )
            )
            if request.path == "/tokenize":
                return web.json_response({"count": 100, "max_model_len": 128})
            if self.reject_context:
                return web.json_response(
                    {
                        "error": {
                            "message": "maximum context length is 128 tokens; prompt contains at least 90 input tokens"
                        }
                    },
                    status=400,
                )
            return web.json_response({"choices": []})

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handler)
        app.router.add_post("/tokenize", handler)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        self.endpoint = f"http://127.0.0.1:{port}/v1/chat/completions"

    async def asyncTearDown(self):
        await self.runner.cleanup()

    async def test_vllm_key_and_trajectory_headers(self):
        headers = {"X-Trajectory-ID": "episode"}
        with patch.dict(os.environ, {"VLLM_API_KEY": "test-local-key"}):
            async with aiohttp.ClientSession() as session:
                await request_completion(session, self.endpoint, {}, headers)
        self.assertEqual(
            self.observed,
            [("/v1/chat/completions", "Bearer test-local-key", "episode")],
        )
        self.assertEqual(headers, {"X-Trajectory-ID": "episode"})

    async def test_explicit_header_has_priority_case_insensitively(self):
        with patch.dict(os.environ, {"VLLM_API_KEY": "environment-key"}):
            async with aiohttp.ClientSession() as session:
                await request_completion(
                    session, self.endpoint, {}, {"authorization": "Bearer explicit-key"}
                )
        self.assertEqual(self.observed[0][1], "Bearer explicit-key")

    async def test_openai_key_fallback_and_anonymous_mode(self):
        with patch.dict(
            os.environ, {"VLLM_API_KEY": "", "OPENAI_API_KEY": "test-openai-key"}
        ):
            async with aiohttp.ClientSession() as session:
                await request_completion(session, self.endpoint, {})
        with patch.dict(os.environ, {"VLLM_API_KEY": "", "OPENAI_API_KEY": ""}):
            async with aiohttp.ClientSession() as session:
                await request_completion(session, self.endpoint, {})
        self.assertEqual(
            [row[1] for row in self.observed], ["Bearer test-openai-key", None]
        )

    async def test_tokenize_retry_preserves_auth(self):
        self.reject_context = True
        with patch.dict(os.environ, {"VLLM_API_KEY": "test-local-key"}):
            async with aiohttp.ClientSession() as session:
                with self.assertRaises(ServerContextLimit) as caught:
                    await request_completion(
                        session,
                        self.endpoint,
                        {"model": "test"},
                        {"X-Trajectory-ID": "episode"},
                        server_context_budget=True,
                    )
        self.assertEqual(caught.exception.prompt_tokens, 100)
        self.assertEqual(
            self.observed,
            [
                ("/v1/chat/completions", "Bearer test-local-key", "episode"),
                ("/tokenize", "Bearer test-local-key", "episode"),
            ],
        )


def chunk(
    delta: dict[str, Any] | None = None,
    *,
    finish_reason: str | None = None,
    index: int = 0,
    usage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "id": "completion-test",
        "object": "chat.completion.chunk",
        "created": 123,
        "model": "test",
        "usage": usage,
        "choices": []
        if usage is not None
        else [
            {
                "index": index,
                "delta": delta or {},
                "finish_reason": finish_reason,
            }
        ],
    }


class CompletionStreaming(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.usage = {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16}
        self.events = [
            chunk({"role": "assistant", "content": "你"}),
            chunk({"content": "好"}),
            chunk(finish_reason="stop"),
            chunk(usage=self.usage),
        ]
        self.failures: list[int | str] = []
        self.requests: list[tuple[dict[str, Any], str | None]] = []
        self.send_done = True
        self.release = asyncio.Event()
        self.started = asyncio.Event()

        async def handler(request: web.Request) -> web.StreamResponse:
            self.requests.append(
                (await request.json(), request.headers.get("X-Request-ID"))
            )
            self.started.set()
            failure = self.failures.pop(0) if self.failures else None
            if isinstance(failure, int):
                return web.Response(text="server diagnostic", status=failure)
            if failure == "disconnect":
                request.transport.close()
                return web.Response()
            if failure == "timeout":
                await self.release.wait()
                return web.Response()
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            if failure in ("partial", "broken"):
                await response.write(
                    b"data: "
                    + json.dumps(chunk({"content": "discard me"})).encode()
                    + b"\n\n"
                )
                if failure == "broken":
                    request.transport.close()
                else:
                    await response.write_eof()
                return response
            # Exercise SSE comments, CRLF, multiline data, UTF-8, and fragmented writes.
            for event in self.events:
                text = json.dumps(event, ensure_ascii=False, indent=2)
                wire = ": heartbeat\r\nevent: message\r\n"
                wire += (
                    "\r\n".join("data: " + line for line in text.splitlines())
                    + "\r\n\r\n"
                )
                encoded = wire.encode()
                block_size = 7 if len(encoded) < 4096 else 8192
                for offset in range(0, len(encoded), block_size):
                    await response.write(encoded[offset : offset + block_size])
            if self.send_done:
                await response.write(b"data: [DONE]\n\n")
            await response.write_eof()
            return response

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handler)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        self.endpoint = f"http://127.0.0.1:{port}/v1/chat/completions"

    async def asyncTearDown(self) -> None:
        self.release.set()
        await self.runner.cleanup()

    async def test_text_metadata_usage_and_unchanged_payload(self) -> None:
        payload = {"model": "test", "stream_options": {"include_usage": False}}
        original = copy.deepcopy(payload)
        async with aiohttp.ClientSession() as session:
            result = await request_completion(session, self.endpoint, payload)
        self.assertEqual(payload, original)
        self.assertTrue(self.requests[0][0]["stream"])
        self.assertEqual(self.requests[0][0]["stream_options"], {"include_usage": True})
        self.assertEqual(result["id"], "completion-test")
        self.assertEqual(result["object"], "chat.completion")
        self.assertEqual(result["model"], "test")
        self.assertEqual(result["usage"], self.usage)
        self.assertEqual(
            result["choices"][0]["message"], {"role": "assistant", "content": "你好"}
        )
        self.assertEqual(result["choices"][0]["finish_reason"], "stop")

    async def test_reasoning_and_interleaved_parallel_tool_calls(self) -> None:
        self.events = [
            chunk({"reasoning_content": "think ", "content": None}),
            chunk(
                {
                    "reasoning_content": "more",
                    "tool_calls": [
                        {
                            "index": 1,
                            "id": "second",
                            "type": "function",
                            "function": {"name": "fin", "arguments": "{"},
                        },
                        {
                            "index": 0,
                            "id": "first",
                            "type": "function",
                            "function": {"name": "render", "arguments": '{"a":'},
                        },
                    ],
                }
            ),
            chunk(
                {
                    "tool_calls": [
                        {"index": 0, "function": {"arguments": "1}"}},
                        {"index": 1, "function": {"name": "ish", "arguments": "}"}},
                    ]
                }
            ),
            chunk(finish_reason="tool_calls"),
            chunk(usage=self.usage),
        ]
        async with aiohttp.ClientSession() as session:
            result = await request_completion(session, self.endpoint, {})
        message = result["choices"][0]["message"]
        self.assertIsNone(message["content"])
        self.assertEqual(message["reasoning_content"], "think more")
        self.assertEqual(
            message["tool_calls"],
            [
                {
                    "id": "first",
                    "type": "function",
                    "function": {"name": "render", "arguments": '{"a":1}'},
                },
                {
                    "id": "second",
                    "type": "function",
                    "function": {"name": "finish", "arguments": "{}"},
                },
            ],
        )

    async def test_multiple_choices_logprobs_and_length_finish(self) -> None:
        first = chunk({"content": "a"})
        first["choices"][0]["logprobs"] = {"content": [{"token": "a", "logprob": -0.1}]}
        second = chunk({"content": "b"}, finish_reason="length")
        second["choices"][0]["logprobs"] = {
            "content": [{"token": "b", "logprob": -0.2}]
        }
        self.events = [
            chunk({"refusal": "no"}, index=1),
            first,
            chunk({"refusal": " thanks"}, index=1, finish_reason="stop"),
            second,
            chunk(usage=self.usage),
        ]
        async with aiohttp.ClientSession() as session:
            result = await request_completion(session, self.endpoint, {"n": 2})
        choices = result["choices"]
        self.assertEqual([choice["index"] for choice in choices], [0, 1])
        self.assertEqual(choices[0]["message"]["content"], "ab")
        self.assertEqual(choices[0]["finish_reason"], "length")
        self.assertEqual(
            [row["token"] for row in choices[0]["logprobs"]["content"]], ["a", "b"]
        )
        self.assertEqual(choices[1]["message"]["refusal"], "no thanks")

    async def test_large_tool_arguments_exceeding_aiohttp_line_limit(self) -> None:
        arguments = json.dumps({"code": "x" * 200_000})
        self.events = [
            chunk(
                {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "large",
                            "type": "function",
                            "function": {"name": "execute", "arguments": arguments},
                        }
                    ]
                }
            ),
            chunk(finish_reason="tool_calls"),
            chunk(usage=self.usage),
        ]
        async with aiohttp.ClientSession() as session:
            result = await request_completion(session, self.endpoint, {})
        self.assertEqual(
            result["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"],
            arguments,
        )

    async def test_disconnect_and_partial_stream_replay_identical_request(self) -> None:
        self.failures = ["disconnect", "partial", "broken"]
        with patch(
            "vision2code_agentic_rl.harness.common.completion_http.asyncio.sleep",
            new_callable=AsyncMock,
        ) as sleep:
            async with aiohttp.ClientSession() as session:
                result = await request_completion(
                    session, self.endpoint, {"seed": 42}, {"X-Request-ID": "turn-1"}
                )
        self.assertEqual(result["choices"][0]["message"]["content"], "你好")
        self.assertEqual(len(self.requests), 4)
        self.assertTrue(all(request == self.requests[0] for request in self.requests))
        self.assertEqual(sleep.await_args_list, [call(1), call(2), call(4)])

    async def test_retryable_http_statuses(self) -> None:
        self.failures = [429, 500, 502, 503, 504]
        with patch(
            "vision2code_agentic_rl.harness.common.completion_http.asyncio.sleep",
            new_callable=AsyncMock,
        ) as sleep:
            async with aiohttp.ClientSession() as session:
                result = await request_completion(session, self.endpoint, {})
        self.assertEqual(result["usage"], self.usage)
        self.assertEqual(len(self.requests), 6)
        self.assertEqual(
            sleep.await_args_list, [call(1), call(2), call(4), call(8), call(16)]
        )

    async def test_http_retry_limit_and_error_body(self) -> None:
        self.failures = [503] * 6
        with patch(
            "vision2code_agentic_rl.harness.common.completion_http.asyncio.sleep",
            new_callable=AsyncMock,
        ) as sleep:
            async with aiohttp.ClientSession() as session:
                with self.assertRaisesRegex(
                    aiohttp.ClientResponseError, "server diagnostic"
                ):
                    await request_completion(session, self.endpoint, {})
        self.assertEqual(len(self.requests), 6)
        self.assertEqual(sleep.await_count, 5)

    async def test_plain_http_400_is_not_retried_even_with_context_budget(self) -> None:
        self.failures = [400]
        with patch(
            "vision2code_agentic_rl.harness.common.completion_http.asyncio.sleep",
            new_callable=AsyncMock,
        ) as sleep:
            async with aiohttp.ClientSession() as session:
                with self.assertRaisesRegex(
                    aiohttp.ClientResponseError, "server diagnostic"
                ):
                    await request_completion(
                        session, self.endpoint, {}, server_context_budget=True
                    )
        self.assertEqual(len(self.requests), 1)
        sleep.assert_not_awaited()

    async def test_connection_retry_limit(self) -> None:
        self.failures = ["disconnect"] * 6
        with patch(
            "vision2code_agentic_rl.harness.common.completion_http.asyncio.sleep",
            new_callable=AsyncMock,
        ) as sleep:
            async with aiohttp.ClientSession() as session:
                with self.assertRaises(aiohttp.ClientConnectionError):
                    await request_completion(session, self.endpoint, {})
        self.assertEqual(len(self.requests), 6)
        self.assertEqual(sleep.await_count, 5)

    async def test_read_timeout_retries(self) -> None:
        self.failures = ["timeout"]
        with patch(
            "vision2code_agentic_rl.harness.common.completion_http.asyncio.sleep",
            new_callable=AsyncMock,
        ) as sleep:
            async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(sock_read=0.1)
            ) as session:
                result = await request_completion(
                    session, self.endpoint, {}, max_attempts=2
                )
        self.assertEqual(result["usage"], self.usage)
        self.assertEqual(len(self.requests), 2)
        sleep.assert_awaited_once_with(1)

    async def test_timeout_limit_keeps_episode_failure_reason(self) -> None:
        self.failures = ["timeout", "timeout"]
        with patch(
            "vision2code_agentic_rl.harness.common.completion_http.asyncio.sleep",
            new_callable=AsyncMock,
        ):
            async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(sock_read=0.1)
            ) as session:
                with self.assertRaisesRegex(TimeoutError, "model_request_timeout"):
                    await request_completion(session, self.endpoint, {}, max_attempts=2)
        self.assertEqual(len(self.requests), 2)

    async def test_cancellation_does_not_retry(self) -> None:
        self.failures = ["timeout"]
        with patch(
            "vision2code_agentic_rl.harness.common.completion_http.asyncio.sleep",
            new_callable=AsyncMock,
        ) as sleep:
            async with aiohttp.ClientSession() as session:
                task = asyncio.create_task(
                    request_completion(session, self.endpoint, {})
                )
                await asyncio.wait_for(self.started.wait(), timeout=5)
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
        self.assertEqual(len(self.requests), 1)
        sleep.assert_not_awaited()

    async def test_missing_done_retries_instead_of_returning_partial_output(
        self,
    ) -> None:
        self.send_done = False
        with patch(
            "vision2code_agentic_rl.harness.common.completion_http.asyncio.sleep",
            new_callable=AsyncMock,
        ):
            async with aiohttp.ClientSession() as session:
                with self.assertRaisesRegex(
                    aiohttp.ClientPayloadError, "before \\[DONE\\]"
                ):
                    await request_completion(session, self.endpoint, {}, max_attempts=2)
        self.assertEqual(len(self.requests), 2)

    async def test_unfinished_choice_retries(self) -> None:
        self.events = [chunk({"content": "unfinished"}), chunk(usage=self.usage)]
        with patch(
            "vision2code_agentic_rl.harness.common.completion_http.asyncio.sleep",
            new_callable=AsyncMock,
        ):
            async with aiohttp.ClientSession() as session:
                with self.assertRaisesRegex(
                    aiohttp.ClientPayloadError, "before all choices finished"
                ):
                    await request_completion(session, self.endpoint, {}, max_attempts=2)
        self.assertEqual(len(self.requests), 2)

    async def test_missing_usage_fails_explicitly_without_retry(self) -> None:
        self.events.pop()
        async with aiohttp.ClientSession() as session:
            with self.assertRaisesRegex(ValueError, "omitted token usage"):
                await request_completion(session, self.endpoint, {})
        self.assertEqual(len(self.requests), 1)

    async def test_in_band_server_error_is_not_a_successful_completion(self) -> None:
        self.events = [{"error": {"message": "stream failed"}}]
        async with aiohttp.ClientSession() as session:
            with self.assertRaisesRegex(RuntimeError, "stream failed"):
                await request_completion(session, self.endpoint, {})
        self.assertEqual(len(self.requests), 1)

    async def test_invalid_attempt_limit_fails_before_connecting(self) -> None:
        async with aiohttp.ClientSession() as session:
            with self.assertRaisesRegex(ValueError, "max_attempts"):
                await request_completion(session, self.endpoint, {}, max_attempts=0)
        self.assertEqual(self.requests, [])


if __name__ == "__main__":
    unittest.main()
