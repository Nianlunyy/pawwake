"""Unit tests for X-Thinking-Level header overriding thinking level in main chat.

Tests:
 1 不带头 → 沿用默认档
 2 合法头覆盖默认档
 3 大小写与空白（" HIGH " → high）
 4 非法值被忽略且不报错
 5 环境变量为空 + 合法头 → 注入；环境变量为空 + 无头 → payload 不含 google 与 reasoning_effort
 6 非 Vertex 端点：reasoning_effort 被覆盖
 7 X-Skip-Conversation-Log: true → 带头也不注入（保持现状）
 8 头值不出现在发往上游的 body 与请求头里
 9 兜底阶段一仍强制 low（复用现有测试，若无则新增）
"""

import asyncio
import io
import json
import logging
import unittest
from unittest.mock import patch, MagicMock

import httpx
from fastapi import Request
from starlette.responses import JSONResponse

import routes.chat as chat_routes
import shared


def _make_mock_request(body: dict, headers: dict = None) -> Request:
    raw_body = json.dumps(body).encode("utf-8")

    async def mock_receive():
        return {
            "type": "http.request",
            "body": raw_body,
            "more_body": False,
        }

    hdrs = [(b"content-type", b"application/json")]
    if headers:
        for k, v in headers.items():
            hdrs.append((k.lower().encode("utf-8"), v.encode("utf-8")))

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/v1/chat/completions",
        "headers": hdrs,
    }
    return Request(scope, receive=mock_receive)


class _MockStreamResponse:
    def __init__(self, status_code=200, headers=None, sse_lines=None, chunk_delay=0.0):
        self.status_code = status_code
        self.headers = headers or {"content-type": "text/event-stream"}
        self.sse_lines = sse_lines or []
        self.chunk_delay = chunk_delay
        self.closed = False

    async def aiter_bytes(self):
        for line in self.sse_lines:
            if self.chunk_delay > 0:
                await asyncio.sleep(self.chunk_delay)
            yield (line + "\n\n").encode("utf-8")

    async def aread(self):
        return b""

    async def aclose(self):
        self.closed = True


class TestThinkingLevelHeader(unittest.TestCase):
    def setUp(self):
        chat_routes._LAST_REQUEST_CACHE.clear()
        shared.XHIGH_UNSUPPORTED_MODELS.clear()
        self.vertex_url = (
            "https://us-central1-aiplatform.googleapis.com/v1/projects/p/locations/l/"
            "publishers/google/models/gemini-2.5-flash:predict"
        )
        self.non_vertex_url = "https://api.openai.com/v1/chat/completions"

    def tearDown(self):
        chat_routes._LAST_REQUEST_CACHE.clear()
        shared.XHIGH_UNSUPPORTED_MODELS.clear()

    def test_1_no_header_uses_default(self):
        """1 不带头 → 沿用默认档"""
        req_body = {
            "model": "google/gemini-2.5-flash",
            "messages": [{"role": "user", "content": "你好"}],
            "stream": False,
            "req_id": "t1_001",
        }
        request = _make_mock_request(req_body)

        captured_payloads = []
        captured_headers = []

        async def mock_post(url, *args, **kwargs):
            captured_payloads.append(kwargs.get("json"))
            captured_headers.append(kwargs.get("headers"))
            return httpx.Response(
                status_code=200,
                headers={"content-type": "application/json"},
                json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]},
                request=httpx.Request("POST", url),
            )

        buf = io.StringIO()
        with patch("sys.stdout", buf):
            with patch.object(shared, "REASONING_EFFORT", "medium"):
                with patch.object(shared, "API_BASE_URL", self.vertex_url):
                    with patch.object(shared, "API_KEY", "test-key"):
                        with patch.object(shared, "get_vertex_access_token", return_value="mock-token"):
                            with patch.object(shared, "DATABASE_ENABLED", False):
                                with patch.object(shared, "CACHE_PARTITION_ENABLED", False):
                                    with patch.object(shared, "FORCE_STREAM", False):
                                        with patch("httpx.AsyncClient.post", side_effect=mock_post):
                                            resp = asyncio.run(chat_routes._chat_completions_inner(request))

        self.assertEqual(resp.status_code, 200)
        self.assertEqual(len(captured_payloads), 1)
        payload = captured_payloads[0]
        self.assertIn("google", payload)
        self.assertEqual(
            payload["google"]["thinking_config"]["thinking_level"],
            "medium",
        )
        out = buf.getvalue()
        self.assertIn("req=t1_001", out)
        self.assertIn("default", out)

    def test_2_valid_header_overrides_default(self):
        """2 合法头覆盖默认档"""
        req_body = {
            "model": "google/gemini-2.5-flash",
            "messages": [{"role": "user", "content": "你好"}],
            "stream": False,
            "req_id": "t2_002",
        }
        request = _make_mock_request(req_body, headers={"X-Thinking-Level": "high"})

        captured_payloads = []

        async def mock_post(url, *args, **kwargs):
            captured_payloads.append(kwargs.get("json"))
            return httpx.Response(
                status_code=200,
                headers={"content-type": "application/json"},
                json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]},
                request=httpx.Request("POST", url),
            )

        buf = io.StringIO()
        with patch("sys.stdout", buf):
            with patch.object(shared, "REASONING_EFFORT", "low"):
                with patch.object(shared, "API_BASE_URL", self.vertex_url):
                    with patch.object(shared, "API_KEY", "test-key"):
                        with patch.object(shared, "get_vertex_access_token", return_value="mock-token"):
                            with patch.object(shared, "DATABASE_ENABLED", False):
                                with patch.object(shared, "CACHE_PARTITION_ENABLED", False):
                                    with patch.object(shared, "FORCE_STREAM", False):
                                        with patch("httpx.AsyncClient.post", side_effect=mock_post):
                                            resp = asyncio.run(chat_routes._chat_completions_inner(request))

        self.assertEqual(resp.status_code, 200)
        self.assertEqual(len(captured_payloads), 1)
        payload = captured_payloads[0]
        self.assertIn("google", payload)
        self.assertEqual(
            payload["google"]["thinking_config"]["thinking_level"],
            "high",
        )
        out = buf.getvalue()
        self.assertIn("req=t2_002", out)
        self.assertIn("header", out)

    def test_3_case_and_whitespace(self):
        """3 大小写与空白（" HIGH " → high）"""
        req_body = {
            "model": "google/gemini-2.5-flash",
            "messages": [{"role": "user", "content": "你好"}],
            "stream": False,
            "req_id": "t3_003",
        }
        request = _make_mock_request(req_body, headers={"X-Thinking-Level": "  HIGH  "})

        captured_payloads = []

        async def mock_post(url, *args, **kwargs):
            captured_payloads.append(kwargs.get("json"))
            return httpx.Response(
                status_code=200,
                headers={"content-type": "application/json"},
                json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]},
                request=httpx.Request("POST", url),
            )

        with patch("sys.stdout", io.StringIO()):
            with patch.object(shared, "REASONING_EFFORT", "low"):
                with patch.object(shared, "API_BASE_URL", self.vertex_url):
                    with patch.object(shared, "API_KEY", "test-key"):
                        with patch.object(shared, "get_vertex_access_token", return_value="mock-token"):
                            with patch.object(shared, "DATABASE_ENABLED", False):
                                with patch.object(shared, "CACHE_PARTITION_ENABLED", False):
                                    with patch.object(shared, "FORCE_STREAM", False):
                                        with patch("httpx.AsyncClient.post", side_effect=mock_post):
                                            resp = asyncio.run(chat_routes._chat_completions_inner(request))

        self.assertEqual(resp.status_code, 200)
        self.assertEqual(len(captured_payloads), 1)
        payload = captured_payloads[0]
        self.assertIn("google", payload)
        self.assertEqual(
            payload["google"]["thinking_config"]["thinking_level"],
            "high",
        )

    def test_4_invalid_value_ignored_and_no_error(self):
        """4 非法值被忽略且不报错"""
        req_body = {
            "model": "google/gemini-2.5-flash",
            "messages": [{"role": "user", "content": "你好"}],
            "stream": False,
            "req_id": "t4_004",
        }
        request = _make_mock_request(req_body, headers={"X-Thinking-Level": "extreme-turbo"})

        captured_payloads = []

        async def mock_post(url, *args, **kwargs):
            captured_payloads.append(kwargs.get("json"))
            return httpx.Response(
                status_code=200,
                headers={"content-type": "application/json"},
                json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]},
                request=httpx.Request("POST", url),
            )

        with self.assertLogs(chat_routes.logger, level="WARNING") as cm:
            with patch("sys.stdout", io.StringIO()):
                with patch.object(shared, "REASONING_EFFORT", "medium"):
                    with patch.object(shared, "API_BASE_URL", self.vertex_url):
                        with patch.object(shared, "API_KEY", "test-key"):
                            with patch.object(shared, "get_vertex_access_token", return_value="mock-token"):
                                with patch.object(shared, "DATABASE_ENABLED", False):
                                    with patch.object(shared, "CACHE_PARTITION_ENABLED", False):
                                        with patch.object(shared, "FORCE_STREAM", False):
                                            with patch("httpx.AsyncClient.post", side_effect=mock_post):
                                                resp = asyncio.run(chat_routes._chat_completions_inner(request))

        self.assertEqual(resp.status_code, 200)
        self.assertEqual(len(captured_payloads), 1)
        payload = captured_payloads[0]
        self.assertIn("google", payload)
        self.assertEqual(
            payload["google"]["thinking_config"]["thinking_level"],
            "medium",
        )
        warning_output = " ".join(cm.output)
        self.assertIn("extreme-turbo", warning_output)

    def test_5_env_empty_behavior(self):
        """5 环境变量为空 + 合法头 → 注入；环境变量为空 + 无头 → payload 不含 google 与 reasoning_effort"""
        req_body = {
            "model": "google/gemini-2.5-flash",
            "messages": [{"role": "user", "content": "你好"}],
            "stream": False,
            "req_id": "t5_005",
        }

        # 5a: 环境变量为空 + 合法头 → 注入
        request_with_header = _make_mock_request(req_body, headers={"X-Thinking-Level": "minimal"})
        captured_a = []

        async def mock_post_a(url, *args, **kwargs):
            captured_a.append(kwargs.get("json"))
            return httpx.Response(
                status_code=200,
                headers={"content-type": "application/json"},
                json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]},
                request=httpx.Request("POST", url),
            )

        with patch("sys.stdout", io.StringIO()):
            with patch.object(shared, "REASONING_EFFORT", ""):
                with patch.object(shared, "API_BASE_URL", self.vertex_url):
                    with patch.object(shared, "API_KEY", "test-key"):
                        with patch.object(shared, "get_vertex_access_token", return_value="mock-token"):
                            with patch.object(shared, "DATABASE_ENABLED", False):
                                with patch.object(shared, "CACHE_PARTITION_ENABLED", False):
                                    with patch.object(shared, "FORCE_STREAM", False):
                                        with patch("httpx.AsyncClient.post", side_effect=mock_post_a):
                                            resp_a = asyncio.run(chat_routes._chat_completions_inner(request_with_header))

        self.assertEqual(resp_a.status_code, 200)
        self.assertEqual(len(captured_a), 1)
        self.assertIn("google", captured_a[0])
        self.assertEqual(
            captured_a[0]["google"]["thinking_config"]["thinking_level"],
            "minimal",
        )

        # 5b: 环境变量为空 + 无头 → payload 不含 google 与 reasoning_effort
        request_no_header = _make_mock_request(req_body)
        captured_b = []

        async def mock_post_b(url, *args, **kwargs):
            captured_b.append(kwargs.get("json"))
            return httpx.Response(
                status_code=200,
                headers={"content-type": "application/json"},
                json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]},
                request=httpx.Request("POST", url),
            )

        with patch("sys.stdout", io.StringIO()):
            with patch.object(shared, "REASONING_EFFORT", ""):
                with patch.object(shared, "API_BASE_URL", self.vertex_url):
                    with patch.object(shared, "API_KEY", "test-key"):
                        with patch.object(shared, "get_vertex_access_token", return_value="mock-token"):
                            with patch.object(shared, "DATABASE_ENABLED", False):
                                with patch.object(shared, "CACHE_PARTITION_ENABLED", False):
                                    with patch.object(shared, "FORCE_STREAM", False):
                                        with patch("httpx.AsyncClient.post", side_effect=mock_post_b):
                                            resp_b = asyncio.run(chat_routes._chat_completions_inner(request_no_header))

        self.assertEqual(resp_b.status_code, 200)
        self.assertEqual(len(captured_b), 1)
        self.assertNotIn("google", captured_b[0])
        self.assertNotIn("reasoning_effort", captured_b[0])

    def test_6_non_vertex_endpoint(self):
        """6 非 Vertex 端点：reasoning_effort 被覆盖"""
        req_body = {
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "你好"}],
            "stream": False,
            "req_id": "t6_006",
        }
        request = _make_mock_request(req_body, headers={"X-Thinking-Level": "high"})
        captured_payloads = []

        async def mock_post(url, *args, **kwargs):
            captured_payloads.append(kwargs.get("json"))
            return httpx.Response(
                status_code=200,
                headers={"content-type": "application/json"},
                json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]},
                request=httpx.Request("POST", url),
            )

        buf = io.StringIO()
        with patch("sys.stdout", buf):
            with patch.object(shared, "REASONING_EFFORT", "low"):
                with patch.object(shared, "API_BASE_URL", self.non_vertex_url):
                    with patch.object(shared, "API_KEY", "test-key"):
                        with patch.object(shared, "DATABASE_ENABLED", False):
                            with patch.object(shared, "CACHE_PARTITION_ENABLED", False):
                                with patch.object(shared, "FORCE_STREAM", False):
                                    with patch("httpx.AsyncClient.post", side_effect=mock_post):
                                        resp = asyncio.run(chat_routes._chat_completions_inner(request))

        self.assertEqual(resp.status_code, 200)
        self.assertEqual(len(captured_payloads), 1)
        payload = captured_payloads[0]
        self.assertEqual(payload.get("reasoning_effort"), "high")
        self.assertNotIn("google", payload)
        out = buf.getvalue()
        self.assertIn("req=t6_006", out)
        self.assertIn("header", out)

    def test_7_skip_conversation_log_priority(self):
        """7 X-Skip-Conversation-Log: true → 带头也不注入（保持现状）"""
        req_body = {
            "model": "google/gemini-2.5-flash",
            "messages": [{"role": "user", "content": "你好"}],
            "stream": False,
            "req_id": "t7_007",
        }
        request = _make_mock_request(
            req_body,
            headers={"X-Thinking-Level": "high", "X-Skip-Conversation-Log": "true"},
        )
        captured_payloads = []

        async def mock_post(url, *args, **kwargs):
            captured_payloads.append(kwargs.get("json"))
            return httpx.Response(
                status_code=200,
                headers={"content-type": "application/json"},
                json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]},
                request=httpx.Request("POST", url),
            )

        with patch("sys.stdout", io.StringIO()):
            with patch.object(shared, "REASONING_EFFORT", "low"):
                with patch.object(shared, "API_BASE_URL", self.vertex_url):
                    with patch.object(shared, "API_KEY", "test-key"):
                        with patch.object(shared, "get_vertex_access_token", return_value="mock-token"):
                            with patch.object(shared, "DATABASE_ENABLED", False):
                                with patch.object(shared, "CACHE_PARTITION_ENABLED", False):
                                    with patch.object(shared, "FORCE_STREAM", False):
                                        with patch("httpx.AsyncClient.post", side_effect=mock_post):
                                            resp = asyncio.run(chat_routes._chat_completions_inner(request))

        self.assertEqual(resp.status_code, 200)
        self.assertEqual(len(captured_payloads), 1)
        payload = captured_payloads[0]
        self.assertNotIn("google", payload)
        self.assertNotIn("reasoning_effort", payload)

    def test_8_header_not_leaked_upstream(self):
        """8 头值不出现在发往上游的 body 与请求头里"""
        req_body = {
            "model": "google/gemini-2.5-flash",
            "messages": [{"role": "user", "content": "你好"}],
            "stream": False,
            "req_id": "t8_008",
        }
        request = _make_mock_request(req_body, headers={"X-Thinking-Level": "high"})
        captured_payloads = []
        captured_headers = []

        async def mock_post(url, *args, **kwargs):
            captured_payloads.append(kwargs.get("json"))
            captured_headers.append(kwargs.get("headers"))
            return httpx.Response(
                status_code=200,
                headers={"content-type": "application/json"},
                json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]},
                request=httpx.Request("POST", url),
            )

        with patch("sys.stdout", io.StringIO()):
            with patch.object(shared, "REASONING_EFFORT", "low"):
                with patch.object(shared, "API_BASE_URL", self.vertex_url):
                    with patch.object(shared, "API_KEY", "test-key"):
                        with patch.object(shared, "get_vertex_access_token", return_value="mock-token"):
                            with patch.object(shared, "DATABASE_ENABLED", False):
                                with patch.object(shared, "CACHE_PARTITION_ENABLED", False):
                                    with patch.object(shared, "FORCE_STREAM", False):
                                        with patch("httpx.AsyncClient.post", side_effect=mock_post):
                                            resp = asyncio.run(chat_routes._chat_completions_inner(request))

        self.assertEqual(resp.status_code, 200)
        self.assertEqual(len(captured_payloads), 1)
        self.assertEqual(len(captured_headers), 1)
        p = captured_payloads[0]
        h = captured_headers[0]

        # 检查发往上游的请求头
        h_keys_lower = [k.lower() for k in h.keys()]
        self.assertNotIn("x-thinking-level", h_keys_lower)
        self.assertNotIn("x_thinking_level", h_keys_lower)
        self.assertNotIn("thinking-level", h_keys_lower)

        # 检查发往上游的请求体整个结构
        p_keys_lower = [str(k).lower() for k in p.keys()]
        self.assertNotIn("x-thinking-level", p_keys_lower)
        self.assertNotIn("x_thinking_level", p_keys_lower)
        self.assertNotIn("thinking_level", p_keys_lower)

    def test_9_fallback_phase1_still_forces_low(self):
        """9 兜底阶段一仍强制 low（复用现有测试，若无则新增）"""
        req_body = {
            "model": "google/gemini-2.5-flash",
            "messages": [{"role": "user", "content": "测试兜底阶段一强制low"}],
            "tools": [{"type": "function", "function": {"name": "search"}}],
            "stream": True,
            "req_id": "t9_009",
        }
        request = _make_mock_request(req_body, headers={"X-Thinking-Level": "high"})

        malformed_sse = [
            'data: {"choices": [{"index": 0, "delta": {"role": "assistant", "content": "thinking"}, "finish_reason": "malformed_function_call"}]}',
            'data: [DONE]',
        ]

        async def mock_stream_send(req, stream=True):
            return _MockStreamResponse(200, sse_lines=malformed_sse)

        captured_phase1_payloads = []

        async def mock_phase1_post(client, url, api_key, payload):
            captured_phase1_payloads.append(dict(payload))
            resp = MagicMock()
            resp.status_code = 200
            resp.json.return_value = {
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "search", "arguments": "{}"}}],
                    },
                    "finish_reason": "tool_calls",
                }],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            }
            return resp

        async def run_flow():
            resp = await chat_routes._chat_completions_inner(request)
            async for _ in resp.body_iterator:
                pass

        with patch("sys.stdout", io.StringIO()):
            with patch.object(shared, "REASONING_EFFORT", "medium"):
                with patch.object(shared, "API_BASE_URL", self.vertex_url):
                    with patch.object(shared, "API_KEY", "test-key"):
                        with patch.object(shared, "get_vertex_access_token", return_value="mock-token"):
                            with patch.object(shared, "DATABASE_ENABLED", False):
                                with patch.object(shared, "CACHE_PARTITION_ENABLED", False):
                                    with patch("httpx.AsyncClient.send", side_effect=mock_stream_send):
                                        with patch("shared.post_chat_completion", side_effect=mock_phase1_post):
                                            asyncio.run(run_flow())

        self.assertGreaterEqual(len(captured_phase1_payloads), 1)
        phase1_payload = captured_phase1_payloads[0]
        self.assertIn("google", phase1_payload)
        self.assertEqual(
            phase1_payload["google"]["thinking_config"]["thinking_level"],
            "low",
            "兜底阶段一必须强制 low，即使请求头传入了 high",
        )

    def test_10_xhigh_header_vertex_and_alias(self):
        """10 X-Thinking-Level: xhigh / x-high 在 Vertex 通道透传为 xhigh"""
        for hdr_val in ("xhigh", "  X-High  ", "x_high"):
            req_body = {
                "model": "google/gemini-helium",
                "messages": [{"role": "user", "content": "测试 xhigh"}],
                "stream": False,
                "req_id": f"t10_{hdr_val.strip()}",
            }
            request = _make_mock_request(req_body, headers={"X-Thinking-Level": hdr_val})
            captured_payloads = []

            async def mock_post(client, url, api_key, payload):
                captured_payloads.append(dict(payload))
                resp = MagicMock()
                resp.status_code = 200
                resp.json.return_value = {
                    "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                }
                return resp

            with patch("sys.stdout", io.StringIO()):
                with patch.object(shared, "REASONING_EFFORT", "high"):
                    with patch.object(shared, "API_BASE_URL", self.vertex_url):
                        with patch.object(shared, "API_KEY", "test-key"):
                            with patch.object(shared, "get_vertex_access_token", return_value="mock-token"):
                                with patch.object(shared, "DATABASE_ENABLED", False):
                                    with patch.object(shared, "CACHE_PARTITION_ENABLED", False):
                                        with patch("shared.post_chat_completion", side_effect=mock_post):
                                            asyncio.run(chat_routes._chat_completions_inner(request))

            self.assertEqual(len(captured_payloads), 1)
            self.assertEqual(
                captured_payloads[0]["google"]["thinking_config"]["thinking_level"],
                "xhigh",
                f"头值 {hdr_val!r} 应归一化并透传为 xhigh",
            )

    def test_11_xhigh_400_nonstream_downgrade_and_remember(self):
        """11 非流式模型不支持 xhigh 返回 400 -> 自动降级 high 重试，且记住该模型后续直接发 high"""
        captured_payloads = []

        async def mock_post(client, url, api_key, payload):
            captured_payloads.append(json.loads(json.dumps(payload)))
            lvl = (payload.get("google") or {}).get("thinking_config", {}).get("thinking_level")
            resp = MagicMock()
            if lvl == "xhigh":
                resp.status_code = 400
                resp.text = '{"error":{"message":"Thinking level XHIGH is not supported for this model"}}'
                return resp
            resp.status_code = 200
            resp.json.return_value = {
                "choices": [{"message": {"role": "assistant", "content": "降级成功"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            }
            return resp

        req1 = _make_mock_request(
            {"model": "gemini-3.1-pro-preview", "messages": [{"role": "user", "content": "第一轮"}], "stream": False, "req_id": "t11_1"},
            headers={"X-Thinking-Level": "xhigh"},
        )
        req2 = _make_mock_request(
            {"model": "google/gemini-3.1-pro-preview", "messages": [{"role": "user", "content": "第二轮"}], "stream": False, "req_id": "t11_2"},
            headers={"X-Thinking-Level": "xhigh"},
        )

        with patch("sys.stdout", io.StringIO()):
            with patch.object(shared, "REASONING_EFFORT", "high"):
                with patch.object(shared, "API_BASE_URL", self.vertex_url):
                    with patch.object(shared, "API_KEY", "test-key"):
                        with patch.object(shared, "get_vertex_access_token", return_value="mock-token"):
                            with patch.object(shared, "DATABASE_ENABLED", False):
                                with patch.object(shared, "CACHE_PARTITION_ENABLED", False):
                                    with patch("shared.post_chat_completion", side_effect=mock_post):
                                        r1 = asyncio.run(chat_routes._chat_completions_inner(req1))
                                        r2 = asyncio.run(chat_routes._chat_completions_inner(req2))

        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r2.status_code, 200)
        # 第一轮 2 次请求（xhigh 400 -> high 200），第二轮直接 1 次请求（high 200）
        self.assertEqual(len(captured_payloads), 3)
        self.assertEqual(captured_payloads[0]["google"]["thinking_config"]["thinking_level"], "xhigh")
        self.assertEqual(captured_payloads[1]["google"]["thinking_config"]["thinking_level"], "high")
        self.assertEqual(captured_payloads[2]["google"]["thinking_config"]["thinking_level"], "high")
        self.assertTrue(shared.is_xhigh_unsupported_model("gemini-3.1-pro-preview"))

    def test_12_xhigh_400_stream_downgrade_and_remember(self):
        """12 流式模型不支持 xhigh 返回 400 -> 自动降级 high 重试并记住模型"""
        sent_levels = []

        class _Err400StreamResp(_MockStreamResponse):
            async def aread(self):
                return b'{"error":{"message":"Thinking level XHIGH is not supported for this model"}}'

        ok_sse = [
            'data: {"choices": [{"index": 0, "delta": {"role": "assistant", "content": "hello"}, "finish_reason": "stop"}]}',
            'data: [DONE]',
        ]

        async def mock_stream_send(req, stream=True):
            payload = json.loads(req.content.decode("utf-8"))
            lvl = (payload.get("google") or {}).get("thinking_config", {}).get("thinking_level")
            sent_levels.append(lvl)
            if lvl == "xhigh":
                return _Err400StreamResp(400)
            return _MockStreamResponse(200, sse_lines=ok_sse)

        req = _make_mock_request(
            {"model": "gemini-3-flash-preview", "messages": [{"role": "user", "content": "流式测试"}], "stream": True, "req_id": "t12_1"},
            headers={"X-Thinking-Level": "xhigh"},
        )

        async def run_flow():
            resp = await chat_routes._chat_completions_inner(req)
            chunks = []
            async for chunk in resp.body_iterator:
                chunks.append(chunk)
            return b"".join(chunks)

        with patch("sys.stdout", io.StringIO()):
            with patch.object(shared, "REASONING_EFFORT", "high"):
                with patch.object(shared, "API_BASE_URL", self.vertex_url):
                    with patch.object(shared, "API_KEY", "test-key"):
                        with patch.object(shared, "get_vertex_access_token", return_value="mock-token"):
                            with patch.object(shared, "DATABASE_ENABLED", False):
                                with patch.object(shared, "CACHE_PARTITION_ENABLED", False):
                                    with patch("httpx.AsyncClient.send", side_effect=mock_stream_send):
                                        body_bytes = asyncio.run(run_flow())

        self.assertEqual(sent_levels, ["xhigh", "high"])
        self.assertIn(b"hello", body_bytes)
        self.assertTrue(shared.is_xhigh_unsupported_model("gemini-3-flash-preview"))

    def test_13_heartbeat_max_thinking_level_cap(self):
        """13 心跳思考等级上限封顶逻辑与设置注册校验"""
        self.assertEqual(shared.cap_thinking_level("xhigh", "medium"), "medium")
        self.assertEqual(shared.cap_thinking_level("high", "medium"), "medium")
        self.assertEqual(shared.cap_thinking_level("medium", "medium"), "medium")
        self.assertEqual(shared.cap_thinking_level("low", "medium"), "low")
        self.assertEqual(shared.cap_thinking_level("xhigh", ""), "xhigh")
        self.assertEqual(shared.cap_thinking_level("", "medium"), "")
        self.assertEqual(shared.SETTINGS_TYPES["HEARTBEAT_MAX_THINKING_LEVEL"]("X-High"), "xhigh")
        self.assertEqual(shared.SETTINGS_TYPES["HEARTBEAT_MAX_THINKING_LEVEL"](""), "")
        self.assertIn("HEARTBEAT_MAX_THINKING_LEVEL", shared.SETTINGS_ALLOW_EMPTY)
        self.assertIn("REASONING_EFFORT", shared.SETTINGS_ALLOW_EMPTY)


if __name__ == "__main__":
    unittest.main()
