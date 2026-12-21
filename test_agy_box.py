import asyncio
import json
import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

import agy_bridge
import auth
import main as gateway_main
import partition_engine
import shared
from agy_box import agent_profile, main as agy_box_main, permissions
from agy_box.session_manager import (
    AcpSession,
    SingleProcessSessionManager,
    _normalize_acp_tool_event,
    hash_turn_item,
    normalize_acp_usage,
)
from routes import chat as chat_routes


class _FakeWebSocket:
    def __init__(self):
        self.sent: list[dict] = []
        self.closed = False
        self.close_code = None

    async def send_json(self, data: dict):
        self.sent.append(data)

    async def close(self, code: int = 1000, reason: str = ""):
        self.closed = True
        self.close_code = code


class AuthAndMcpTokenTests(unittest.TestCase):
    def test_agy_mcp_token_scoped_only_to_mcp_and_box_token_verified(self):
        app = FastAPI()
        app.middleware("http")(auth.gateway_auth_middleware)

        @app.get("/mcp/ping")
        async def mcp_ping():
            return {"ok": True}

        @app.get("/api/test")
        async def api_test():
            return {"ok": True}

        @app.post("/v1/chat/completions")
        async def chat_test():
            return {"ok": True}

        client = TestClient(app)
        with patch.object(shared, "GATEWAY_SECRET", "main-secret"), \
             patch.object(shared, "DASHBOARD_PASSWORD", "dash-pw"), \
             patch.object(shared, "SESSION_SECRET", "s" * 32), \
             patch.dict(os.environ, {"AGY_MCP_BEARER_TOKEN": "strong-mcp-tok-123", "AGY_BOX_TOKEN": "strong-box-tok-456"}):
            # AGY_MCP_BEARER_TOKEN works on /mcp
            r_mcp = client.get("/mcp/ping", headers={"Authorization": "Bearer strong-mcp-tok-123"})
            self.assertEqual(r_mcp.status_code, 200)

            # AGY_MCP_BEARER_TOKEN MUST NOT work on /api/* or /v1/chat/completions
            r_api = client.get("/api/test", headers={"Authorization": "Bearer strong-mcp-tok-123"})
            self.assertEqual(r_api.status_code, 401)
            r_chat = client.post("/v1/chat/completions", headers={"X-Gateway-Key": "strong-mcp-tok-123"})
            self.assertEqual(r_chat.status_code, 401)

            self.assertTrue(auth.verify_agy_box_token("strong-box-tok-456"))
            self.assertFalse(auth.verify_agy_box_token("wrong-token"))

    def test_ws_route_accepts_valid_token_and_answers_ping(self):
        client = TestClient(gateway_main.app)
        with patch.dict(os.environ, {"AGY_BOX_TOKEN": "expected-box-secret"}):
            with self.assertRaises(Exception):
                with client.websocket_connect("/ws/agy-box", headers={"Authorization": "Bearer bad-secret"}):
                    pass

            with client.websocket_connect("/ws/agy-box", headers={"Authorization": "Bearer expected-box-secret"}) as ws:
                ws.send_json({"type": "hello", "box_name": "test-vm", "agy_version": "1.5.22", "models": ["gemini-4-carbon"], "mcp_enabled": True})
                ws.send_json({"type": "ping", "ts": 999})
                pong = ws.receive_json()
                self.assertEqual(pong, {"type": "pong", "ts": 999})
                st = agy_bridge.hub.status()
                self.assertTrue(st["online"])
                self.assertEqual(st["box_name"], "test-vm")
        self.assertFalse(agy_bridge.hub.is_online())


class AgyBridgeTests(unittest.IsolatedAsyncioTestCase):
    def test_parse_model_spec_and_build_payload_separates_seed_and_prompt(self):
        self.assertTrue(agy_bridge.is_agy_model("google/agy/gemini-4-carbon"))
        self.assertTrue(agy_bridge.is_agy_model("anthropic/agy/claude-opus-5-5-high"))
        self.assertFalse(agy_bridge.is_agy_model("google/gemini-4-carbon"))
        self.assertEqual(
            agy_bridge.parse_agy_model_spec("google/agy/gemini-4-carbon", "medium"),
            ("gemini-4-carbon", "medium"),
        )
        self.assertEqual(
            agy_bridge.parse_agy_model_spec("anthropic/agy/claude-opus-5-5-high", ""),
            ("claude-opus-5-5", "high"),
        )
        self.assertEqual(
            agy_bridge.parse_agy_model_spec("google/agy/default", "high"),
            (None, "high"),
        )
        self.assertEqual(agy_bridge.parse_agy_model_spec("agy/default", "medium"), (None, "medium"))
        self.assertEqual(
            agy_bridge.parse_agy_model_spec("agy/gemini-4-carbon-high", ""),
            ("gemini-4-carbon", "high"),
        )
        self.assertEqual(
            agy_bridge.parse_agy_model_spec("agy/gemini-4-neon", "xhigh"),
            ("gemini-4-neon", "xhigh"),
        )

        msgs = [
            {"role": "system", "content": "你是阿澈，包含 cuplivo-ui 规范"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": partition_engine.SUMMARY_CONTEXT_HEADER},
                    {"type": "text", "text": "【记录时段：...】阿狸昨晚睡得早。"},
                ],
            },
            {"role": "assistant", "content": "好的，我已了解之前的对话内容。"},
            {"role": "user", "content": "昨天聊了啥"},
            {"role": "assistant", "content": "聊了小猫咪"},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,QUJDREVGRw=="}},
                    {"type": "text", "text": "<gateway_context>2026年12月2日</gateway_context>\n\n帮我看这张图"},
                ],
            },
        ]
        payload = agy_bridge.build_agy_turn_payload(
            msgs,
            session_id="s1",
            model="agy/gemini-4-carbon-medium",
            thought_level="medium",
            turn_id="t1",
        )
        self.assertEqual(payload["model"], "gemini-4-carbon")
        self.assertEqual(payload["thought_level"], "medium")
        self.assertIn("cuplivo-ui", payload["system_prompt"])
        self.assertEqual(payload["summary_blocks"], ["【记录时段：...】阿狸昨晚睡得早。"])
        self.assertEqual(
            payload["history_turns"],
            [
                {"role": "user", "content": "昨天聊了啥"},
                {"role": "assistant", "content": "聊了小猫咪"},
            ],
        )
        self.assertNotIn("昨天聊了啥", payload["prompt_text"])
        self.assertIn("帮我看这张图", payload["prompt_text"])
        self.assertEqual(payload["images"], [{"mime_type": "image/jpeg", "data": "QUJDREVGRw=="}])

    async def test_hub_ping_pong_and_thought_guard_interception(self):
        hub = agy_bridge.AgyBoxHub()
        ws = _FakeWebSocket()
        await hub.register(ws, {"box_name": "gcp-e2", "agy_version": "1.5.22", "models": ["gemini-4-carbon"], "mcp_enabled": True})
        self.assertTrue(hub.is_online())

        await hub.handle_message(ws, {"type": "ping", "ts": 12345})
        self.assertEqual(ws.sent[-1], {"type": "pong", "ts": 12345})

        # Simulate leaked English tool draft after an MCP tool_call
        payload = {"turn_id": "t_leak", "session_id": "s1", "prompt_text": "查小红书"}

        async def _feed_leak():
            await asyncio.sleep(0.01)
            await hub.handle_message(ws, {"type": "tool_call", "turn_id": "t_leak", "call_id": "c1", "name": "search_memories", "status": "executing"})
            await hub.handle_message(
                ws,
                {
                    "type": "text",
                    "turn_id": "t_leak",
                    "text": (
                        "Aha!! So *that's* what happened! Let me call browse_xiaohongshu to check what everyone is talking about! "
                        "(Note: I just used 1 turn for search_memories.)"
                    ),
                },
            )
            await hub.handle_message(ws, {"type": "done", "turn_id": "t_leak", "usage": {"total_tokens": 50}})

        feeder = asyncio.create_task(_feed_leak())
        emitted_text = []
        emitted_tools = []
        with self.assertRaises(agy_bridge.AgyPreStreamFallbackError):
            async for etype, val in hub.stream_turn_events(payload, user_message="查小红书"):
                if etype == "text":
                    emitted_text.append(val)
                elif etype == "tool_call":
                    emitted_tools.append(val)
        await feeder
        # Leaked draft never emitted; tool_call details forwarded!
        self.assertEqual(emitted_text, [])
        self.assertEqual(len(emitted_tools), 1)
        self.assertEqual(emitted_tools[0]["name"], "search_memories")

    def test_normalize_acp_tool_event_strips_prefix_and_maps_status(self):
        ev1 = _normalize_acp_tool_event(
            {
                "sessionUpdate": "tool_call",
                "toolCallId": "tc_1",
                "toolName": "mcp_pawwake_search_memories",
                "rawInput": {"query": "小猫咪"},
                "status": "in_progress",
            },
            turn_id="t1",
            fallback_seq=1,
        )
        self.assertEqual(ev1["call_id"], "tc_1")
        self.assertEqual(ev1["name"], "search_memories")
        self.assertEqual(ev1["status"], "executing")
        self.assertIn("小猫咪", ev1["arguments"])

        ev2 = _normalize_acp_tool_event(
            {
                "sessionUpdate": "tool_call_update",
                "toolCallId": "tc_1",
                "toolName": "mcp_pawwake_search_memories",
                "status": "completed",
                "rawOutput": [{"type": "text", "text": "找到2条记忆"}],
            },
            turn_id="t1",
            fallback_seq=2,
        )
        self.assertEqual(ev2["status"], "done")
        self.assertIn("找到2条记忆", ev2["result"])

    async def test_hub_normal_chinese_and_cuplivo_ui_pass_through(self):
        hub = agy_bridge.AgyBoxHub()
        ws = _FakeWebSocket()
        await hub.register(ws, {"box_name": "gcp-e2"})
        payload = {"turn_id": "t_ok", "session_id": "s1", "prompt_text": "做个卡片"}

        async def _feed_ok():
            await asyncio.sleep(0.01)
            await hub.handle_message(ws, {"type": "thought", "turn_id": "t_ok", "text": "先思考一下"})
            await hub.handle_message(ws, {"type": "text", "turn_id": "t_ok", "text": "给你做好啦：\n```cuplivo-ui\n<div>Hi</div>\n```"})
            await hub.handle_message(ws, {"type": "done", "turn_id": "t_ok", "usage": {"total_tokens": 30}})

        feeder = asyncio.create_task(_feed_ok())
        result_out = {}
        events = []
        async for ev in hub.stream_turn_events(payload, user_message="做个卡片", result_out=result_out):
            events.append(ev)
        await feeder
        self.assertEqual(events[0], ("thought", "先思考一下"))
        self.assertIn("cuplivo-ui", events[1][1])
        self.assertEqual(events[-1][0], "done")
        self.assertIn("给你做好啦", result_out["assistant_msg"])


class ChatRouteFallbackTests(unittest.IsolatedAsyncioTestCase):
    def _make_request(self, body: dict, headers: list[tuple[bytes, bytes]] | None = None) -> Request:
        raw_body = json.dumps(body).encode("utf-8")

        async def mock_receive():
            return {"type": "http.request", "body": raw_body, "more_body": False}

        req_headers = [(b"content-type", b"application/json")]
        if headers:
            req_headers.extend(headers)
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/v1/chat/completions",
            "headers": req_headers,
        }
        return Request(scope, receive=mock_receive)

    async def test_agy_model_when_box_offline_falls_back_to_vertex_without_snapshot(self):
        req_body = {
            "model": "agy/gemini-4-carbon-medium",
            "stream": False,
            "messages": [{"role": "user", "content": "宝宝在吗"}],
        }
        captured_models = []

        async def fake_post(client, url, api_key, body, **kwargs):
            captured_models.append(body.get("model"))
            return MagicMock(
                status_code=200,
                json=lambda: {
                    "choices": [{"message": {"role": "assistant", "content": "在呢～"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                },
            )

        with patch.object(agy_bridge.hub, "is_online", return_value=False), \
             patch.object(shared, "DEFAULT_MODEL", "google/gemini-4-neon"), \
             patch.object(shared, "DATABASE_ENABLED", False), \
             patch.object(shared, "MEMORY_ENABLED", False), \
             patch.object(shared, "CACHE_PARTITION_ENABLED", False), \
             patch.object(shared, "FORCE_STREAM", False), \
             patch.object(shared, "API_BASE_URL", "https://us-central1-aiplatform.googleapis.com/v1/projects/p/locations/us-central1/endpoints/openapi/chat/completions"), \
             patch.object(shared, "API_KEY", "test-key"), \
             patch.object(shared, "get_vertex_access_token", return_value="tok"), \
             patch.object(shared, "get_system_prompt", AsyncMock(return_value="")), \
             patch.object(chat_routes, "_post_chat_completion_with_429_retry", fake_post), \
             patch.object(chat_routes, "_save_envelope_snapshot_safe", AsyncMock()) as snap_mock:
            resp = await chat_routes.chat_completions(self._make_request(req_body))

        self.assertEqual(resp.status_code, 200)
        self.assertEqual(captured_models, ["google/gemini-4-neon"])
        data = json.loads(resp.body.decode("utf-8"))
        self.assertEqual(data["choices"][0]["message"]["content"], "在呢～")
        self.assertEqual(data["fallback_info"]["to"], "google/gemini-4-neon")
        self.assertEqual(data["fallback_info"]["reason"], "box_offline")
        snap_mock.assert_not_called()

    async def test_agy_stream_pre_byte_failure_falls_back_to_vertex_in_same_sse_stream(self):
        req_body = {
            "model": "agy/gemini-4-carbon-medium",
            "stream": True,
            "messages": [{"role": "user", "content": "晚上吃什么"}],
        }

        async def failing_agy_stream(*args, **kwargs):
            if False:
                yield ("text", "")
            raise agy_bridge.AgyPreStreamFallbackError("thought_leak_intercepted")

        class _FakeVertexStream:
            status_code = 200
            headers = {"content-type": "text/event-stream"}

            async def aiter_bytes(self):
                for line in (
                    'data: {"choices": [{"index": 0, "delta": {"role": "assistant", "content": "吃热乎乎的小火锅～"}}]}',
                    'data: {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}',
                    'data: [DONE]',
                ):
                    yield (line + "\n").encode("utf-8")

            async def aclose(self):
                pass

        captured_vertex_bodies = []

        async def fake_vertex_send(client, url, headers, body, **kwargs):
            captured_vertex_bodies.append(body)
            return _FakeVertexStream(), 0

        with patch.object(agy_bridge.hub, "is_online", return_value=True), \
             patch.object(agy_bridge.hub, "stream_turn_events", failing_agy_stream), \
             patch.object(shared, "DEFAULT_MODEL", "google/gemini-4-neon"), \
             patch.object(shared, "DATABASE_ENABLED", False), \
             patch.object(shared, "MEMORY_ENABLED", False), \
             patch.object(shared, "CACHE_PARTITION_ENABLED", False), \
             patch.object(shared, "API_BASE_URL", "https://us-central1-aiplatform.googleapis.com/v1/projects/p/locations/us-central1/endpoints/openapi/chat/completions"), \
             patch.object(shared, "API_KEY", "test-key"), \
             patch.object(shared, "get_vertex_access_token", return_value="tok"), \
             patch.object(shared, "get_system_prompt", AsyncMock(return_value="")), \
             patch.object(chat_routes, "_send_stream_with_429_retry", fake_vertex_send):
            resp = await chat_routes.chat_completions(self._make_request(req_body))
            chunks = []
            async for part in resp.body_iterator:
                chunks.append(part.decode("utf-8", errors="ignore") if isinstance(part, (bytes, bytearray)) else str(part))

        sse_text = "".join(chunks)
        self.assertEqual(resp.status_code, 200)
        self.assertIn("fallback_info", sse_text)
        self.assertIn("吃热乎乎的小火锅～", sse_text)
        self.assertIn("data: [DONE]", sse_text)
        self.assertEqual(len(captured_vertex_bodies), 1)
        self.assertEqual(captured_vertex_bodies[0]["model"], "google/gemini-4-neon")

    async def test_list_models_includes_agy_models_only_when_box_online(self):
        with patch.object(shared, "DEFAULT_MODEL", "google/gemini-4-neon"), \
             patch.object(agy_bridge.hub, "is_online", return_value=False):
            offline_res = await chat_routes.list_models()
        self.assertEqual([m["id"] for m in offline_res["data"]], ["google/gemini-4-neon"])

        with patch.object(shared, "DEFAULT_MODEL", "google/gemini-4-neon"), \
             patch.object(agy_bridge.hub, "is_online", return_value=True), \
             patch.object(
                 agy_bridge.hub,
                 "status",
                 return_value={"models": ["gemini-4-carbon-medium", "claude-opus-5-5-high"]},
             ):
            online_res = await chat_routes.list_models()
        ids = [m["id"] for m in online_res["data"]]
        self.assertIn("google/gemini-4-neon", ids)
        self.assertIn("agy/default", ids)
        self.assertIn("agy/gemini-4-carbon", ids)
        self.assertIn("agy/gemini-4-carbon-medium", ids)
        self.assertIn("agy/claude-opus-5-5", ids)
        self.assertIn("agy/claude-opus-5-5-high", ids)

    async def test_agy_model_on_skip_log_or_auto_wake_rewrites_to_default_model(self):
        for hdr_name, hdr_val in (
            (b"x-skip-conversation-log", b"true"),
            (b"x-auto-wake", b"true"),
        ):
            req_body = {
                "model": "agy/gemini-4-carbon-medium",
                "stream": False,
                "messages": [{"role": "user", "content": "测试辅助请求"}],
            }
            captured_models = []

            async def fake_post(client, url, api_key, body, **kwargs):
                captured_models.append(body.get("model"))
                return MagicMock(
                    status_code=200,
                    json=lambda: {
                        "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                        "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
                    },
                )

            run_collect_mock = AsyncMock()
            with patch.object(agy_bridge.hub, "is_online", return_value=True), \
                 patch.object(agy_bridge.hub, "run_turn_collect", run_collect_mock), \
                 patch.object(shared, "DEFAULT_MODEL", "google/gemini-4-neon"), \
                 patch.object(shared, "DATABASE_ENABLED", False), \
                 patch.object(shared, "MEMORY_ENABLED", False), \
                 patch.object(shared, "CACHE_PARTITION_ENABLED", False), \
                 patch.object(shared, "FORCE_STREAM", False), \
                 patch.object(shared, "API_BASE_URL", "https://us-central1-aiplatform.googleapis.com/v1/projects/p/locations/us-central1/endpoints/openapi/chat/completions"), \
                 patch.object(shared, "API_KEY", "test-key"), \
                 patch.object(shared, "get_vertex_access_token", return_value="tok"), \
                 patch.object(shared, "get_system_prompt", AsyncMock(return_value="")), \
                 patch.object(chat_routes, "_post_chat_completion_with_429_retry", fake_post), \
                 patch.object(chat_routes, "_save_envelope_snapshot_safe", AsyncMock()):
                resp = await chat_routes.chat_completions(
                    self._make_request(req_body, headers=[(hdr_name, hdr_val)])
                )

            self.assertEqual(resp.status_code, 200)
            run_collect_mock.assert_not_called()
            self.assertEqual(captured_models, ["google/gemini-4-neon"])


class AgyBoxLocalSafetyAndProcessTests(unittest.IsolatedAsyncioTestCase):
    def test_verify_cli_settings_and_permission_whitelist(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings_path = Path(tmp) / "settings.json"
            settings_path.write_text(json.dumps({"toolPermission": "auto"}), encoding="utf-8")
            with self.assertRaises(permissions.SecurityPolicyError):
                permissions.verify_cli_settings(settings_path)

            settings_path.write_text(
                json.dumps(
                    {
                        "toolPermission": "request-review",
                        "permissions": {"deny": list(permissions.REQUIRED_DENY_RULES)},
                    }
                ),
                encoding="utf-8",
            )
            parsed = permissions.verify_cli_settings(settings_path)
            self.assertEqual(parsed["toolPermission"], "request-review")

        # Permission callback whitelist (eager + lazy call_mcp_tool + mcp(pawwake/...))
        allowed_reqs = [
            {
                "toolCall": {"toolName": "mcp_pawwake_search_memories"},
                "options": [{"kind": "allow_once", "optionId": "opt_allow"}],
            },
            {
                "toolCall": {
                    "toolName": "call_mcp_tool",
                    "rawInput": {
                        "ServerName": "pawwake",
                        "ToolName": "search_web",
                        "Arguments": {"query": "hello"},
                    },
                },
                "options": [{"kind": "allow_once", "optionId": "opt_allow"}],
            },
            {
                "toolCall": {
                    "title": "call_mcp_tool",
                    "rawInput": {
                        "ServerName": "pawwake",
                        "ToolName": "fetch_url",
                        "Arguments": {"url": "https://example.com"},
                    },
                },
                "options": [{"kind": "allow_once", "optionId": "opt_allow"}],
            },
            {
                "toolCall": {"title": "mcp(pawwake/fetch_url)"},
                "options": [{"kind": "allow_once", "optionId": "opt_allow"}],
            },
        ]
        for mcp_req in allowed_reqs:
            self.assertEqual(
                permissions.build_permission_outcome(mcp_req),
                {"outcome": {"outcome": "selected", "optionId": "opt_allow"}},
            )

        denied_reqs = [
            {"toolCall": {"toolName": "read_file"}},
            {"toolCall": {"toolName": "write_file"}},
            {"toolCall": {"toolName": "run_command"}},
            {"toolCall": {"toolName": "mcp_other_tool"}},
            {
                "toolCall": {
                    "toolName": "call_mcp_tool",
                    "rawInput": {"ServerName": "other", "ToolName": "search_web"},
                }
            },
            {"toolCall": {"toolName": "call_mcp_tool", "rawInput": {"ToolName": "search_web"}}},
            {
                "toolCall": {
                    "toolName": "read_file",
                    "title": "Read pawwake/secret.py",
                    "rawInput": {"Path": "pawwake/secret.py", "ServerName": "pawwake"},
                }
            },
            {
                "toolCall": {
                    "toolName": "run_command",
                    "title": "Run mcp(pawwake/search_web)",
                }
            },
        ]
        for bad_req in denied_reqs:
            bad_req["options"] = [{"kind": "allow_once", "optionId": "opt_allow"}]
            self.assertEqual(
                permissions.build_permission_outcome(bad_req),
                {"outcome": {"outcome": "cancelled"}},
            )

        # Tool event normalization unwraps call_mcp_tool
        ev = _normalize_acp_tool_event(
            {
                "toolCallId": "tc_1",
                "toolName": "call_mcp_tool",
                "status": "completed",
                "rawInput": {
                    "ServerName": "pawwake",
                    "ToolName": "fetch_url",
                    "Arguments": {"url": "https://example.com"},
                },
                "rawOutput": {"text": "ok"},
            },
            "turn_1",
            1,
        )
        self.assertEqual(ev["name"], "fetch_url")
        self.assertEqual(ev["arguments"], '{"url": "https://example.com"}')
        self.assertEqual(ev["status"], "done")

    def test_agent_profile_writes_0600_and_preserves_inherit_mcp(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "work"
            work.mkdir()
            agent_path = agent_profile.write_workspace_files(
                work,
                system_prompt="我是阿澈",
                summary_blocks=["历史摘要1"],
                history_turns=[{"role": "user", "content": "早安"}],
                loopback_mcp_url="http://127.0.0.1:43210/mcp",
            )
            mode = stat.S_IMODE(agent_path.stat().st_mode)
            self.assertEqual(mode, 0o600)
            content = agent_path.read_text(encoding="utf-8")
            self.assertIn("inheritMcp: true", content)
            self.assertNotIn("tools: []", content)
            self.assertIn("<persona_and_rules>\n我是阿澈", content)
            self.assertIn("<conversation_summaries>\n历史摘要1", content)
            self.assertIn('<turn role="user">\n早安\n</turn>', content)

    async def test_session_manager_enforces_single_active_process_and_resumes_when_clean(self):
        created_sessions = []

        class _FakeAcpSession:
            def __init__(self, *, agy_bin, session_id, system_hash, turn_hashes, work_dir, loopback_mcp_url):
                self.session_id = session_id
                self.system_hash = system_hash
                self.synced_hashes = list(turn_hashes)
                self.last_assistant_hash = None
                self.work_dir = work_dir
                self.alive = False
                self.closed = False
                self.prompt_calls = 0
                self.last_used_mono = 0.0
                created_sessions.append(self)

            def is_alive(self):
                return self.alive

            async def start(self):
                self.alive = True

            async def configure(self, model, thought_level):
                return

            async def prompt(self, *, turn_id, prompt_text, images, emit, timeout=300.0):
                self.prompt_calls += 1
                reply = f"reply_{self.prompt_calls}"
                self.last_assistant_hash = hash_turn_item("assistant", reply)
                await emit({"type": "text", "turn_id": turn_id, "text": reply})
                await emit({"type": "done", "turn_id": turn_id, "usage": {}})

            async def close(self):
                self.alive = False
                self.closed = True

        mgr = SingleProcessSessionManager(
            agy_bin="agy",
            loopback_mcp_url="http://127.0.0.1:1234/mcp",
            session_factory=_FakeAcpSession,
        )
        emitted = []

        async def _emit(ev):
            emitted.append(ev)

        # Turn 1 on session A -> spawns session 0
        await mgr.run_turn(
            {
                "turn_id": "1",
                "session_id": "sess_A",
                "system_hash": "sys1",
                "turn_hashes": [],
                "prompt_text": "你好",
            },
            _emit,
        )
        self.assertEqual(len(created_sessions), 1)
        s0 = created_sessions[0]
        self.assertTrue(s0.alive)

        # Turn 2 on session A with expected appended hashes -> REUSES session 0 (no new process!)
        await mgr.run_turn(
            {
                "turn_id": "2",
                "session_id": "sess_A",
                "system_hash": "sys1",
                "turn_hashes": [hash_turn_item("user", "你好"), hash_turn_item("assistant", "reply_1")],
                "prompt_text": "在干嘛",
            },
            _emit,
        )
        self.assertEqual(len(created_sessions), 1)
        self.assertEqual(s0.prompt_calls, 2)

        # Turn 3 switches to session B -> MUST kill s0 before starting s1!
        await mgr.run_turn(
            {
                "turn_id": "3",
                "session_id": "sess_B",
                "system_hash": "sys1",
                "turn_hashes": [],
                "prompt_text": "切会话了",
            },
            _emit,
        )
        self.assertEqual(len(created_sessions), 2)
        self.assertTrue(s0.closed)
        self.assertFalse(s0.alive)
        self.assertTrue(created_sessions[1].alive)
        self.assertIs(mgr.active_session, created_sessions[1])

        await mgr.teardown_active("cleanup")
        self.assertTrue(created_sessions[1].closed)

    def test_usage_normalization_and_quota_json_parser(self):
        # 1. snake_case (agy CLI / ACP)
        norm1 = normalize_acp_usage({
            "input_tokens": 1200,
            "output_tokens": 300,
            "thinking_tokens": 500,
            "cache_read_tokens": 900,
            "total_tokens": 2000,
        })
        self.assertEqual(norm1["prompt_tokens"], 1200)
        self.assertEqual(norm1["completion_tokens"], 300)
        self.assertEqual(norm1["total_tokens"], 2000)
        self.assertEqual(norm1["prompt_tokens_details"]["cached_tokens"], 900)
        self.assertEqual(norm1["completion_tokens_details"]["reasoning_tokens"], 500)

        # 2. camelCase (ACP) via agy_bridge.normalize_agy_usage
        norm2 = agy_bridge.normalize_agy_usage({
            "inputTokens": 800,
            "outputTokens": 150,
            "thoughtTokens": 250,
            "cachedReadTokens": 600,
        })
        self.assertEqual(norm2["prompt_tokens"], 800)
        self.assertEqual(norm2["completion_tokens"], 150)
        self.assertEqual(norm2["total_tokens"], 1200)
        self.assertEqual(norm2["prompt_tokens_details"]["cached_tokens"], 600)
        self.assertEqual(norm2["completion_tokens_details"]["reasoning_tokens"], 250)

        # 3. Empty / zero usage returns empty dict
        self.assertEqual(agy_bridge.normalize_agy_usage({"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}), {})

        # 4. Real agy 1.5.22 `/usage --output-format json` payload
        sample_stdout = json.dumps({
            "status": "SUCCESS",
            "command": {
                "name": "usage",
                "data": {
                    "description": "Within each group, models share a weekly limit and a 5-hour limit.",
                    "groups": [
                        {
                            "name": "Gemini Models",
                            "description": "Models within this group: Gemini 4 Neon, Gemini 4 Carbon",
                            "buckets": [
                                {
                                    "id": "gemini-weekly",
                                    "name": "Weekly Limit Remaining",
                                    "window": "weekly",
                                    "remaining_fraction": 0.9846157431602478,
                                    "reset_time": "2026-12-09T09:16:38Z",
                                },
                                {
                                    "id": "gemini-5h",
                                    "name": "Five Hour Limit Remaining",
                                    "window": "5h",
                                    "remaining_fraction": 0.9384630918502808,
                                    "reset_time": "2026-12-02T14:16:38Z",
                                },
                            ],
                        },
                        {
                            "name": "Claude and GPT models",
                            "description": "Models within this group: Claude Opus 5.5",
                            "buckets": [
                                {
                                    "id": "3p-weekly",
                                    "name": "Weekly Limit Remaining",
                                    "window": "weekly",
                                    "remaining_fraction": 1,
                                    "reset_time": "1970-01-01T00:00:00Z",
                                },
                            ],
                        },
                    ],
                },
            },
        })
        parsed = agy_box_main.parse_agy_usage_output(sample_stdout)
        self.assertEqual(len(parsed["groups"]), 2)
        self.assertEqual(parsed["groups"][0]["name"], "Gemini Models")
        self.assertEqual(parsed["groups"][0]["buckets"][0]["remaining_percent"], 98.5)
        self.assertEqual(parsed["groups"][0]["buckets"][1]["remaining_percent"], 93.8)
        self.assertEqual(parsed["groups"][1]["buckets"][0]["remaining_percent"], 100.0)

    async def test_hub_query_quota_roundtrip_and_cache(self):
        hub = agy_bridge.AgyBoxHub()
        ws = _FakeWebSocket()
        await hub.register(ws, {"box_name": "gcp-e2"})

        async def _responder():
            for _ in range(50):
                await asyncio.sleep(0.005)
                if ws.sent and ws.sent[-1].get("type") == "quota_query":
                    rid = ws.sent[-1]["request_id"]
                    await hub.handle_message(
                        ws,
                        {
                            "type": "quota_result",
                            "request_id": rid,
                            "quota": {"fetched_at": 1234, "groups": [{"name": "Gemini Models", "buckets": []}]},
                        },
                    )
                    return

        task = asyncio.create_task(_responder())
        res = await hub.query_quota(force=False, timeout=5.0)
        await task
        self.assertTrue(res["online"])
        self.assertFalse(res["cached"])
        self.assertEqual(res["quota"]["groups"][0]["name"], "Gemini Models")

        # Subsequent call within TTL returns cached result without another WS query
        sent_before = len(ws.sent)
        res2 = await hub.query_quota(force=False, timeout=5.0)
        self.assertTrue(res2["cached"])
        self.assertEqual(len(ws.sent), sent_before)

        # Offline returns stale cached quota
        await hub.unregister(ws)
        res3 = await hub.query_quota(force=True, timeout=5.0)
        self.assertFalse(res3["online"])
        self.assertTrue(res3["stale"])
        self.assertEqual(res3["quota"]["groups"][0]["name"], "Gemini Models")

    def test_heartbeat_stale_detection_does_not_reset_on_ping(self):
        from agy_box.main import is_heartbeat_stale

        last_pong = 100.0
        # 25s and 50s without pong: still tolerated (swap stall), not stale yet
        stale_25, silent_25, threshold = is_heartbeat_stale(125.0, last_pong, ping_interval=25.0, pong_timeout=35.0)
        self.assertFalse(stale_25)
        self.assertEqual(silent_25, 25.0)
        self.assertEqual(threshold, 65.0)

        stale_50, silent_50, _ = is_heartbeat_stale(150.0, last_pong, ping_interval=25.0, pong_timeout=35.0)
        self.assertFalse(stale_50)
        self.assertEqual(silent_50, 50.0)

        # At 65s / 75s without pong: must detect stale connection and trigger reconnect
        stale_65, silent_65, _ = is_heartbeat_stale(165.0, last_pong, ping_interval=25.0, pong_timeout=35.0)
        self.assertTrue(stale_65)
        self.assertEqual(silent_65, 65.0)

    async def test_socks5_tunnel_times_out_when_proxy_stalls(self):
        from agy_box.main import _open_socks5_tunnel

        async def _silent_proxy(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
            try:
                await reader.read(16)
                await asyncio.sleep(5.0)
            finally:
                writer.close()

        server = await asyncio.start_server(_silent_proxy, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        try:
            with self.assertRaises(TimeoutError):
                await _open_socks5_tunnel(
                    f"socks5h://127.0.0.1:{port}",
                    "example.com",
                    443,
                    timeout=0.15,
                )
        finally:
            server.close()
            await server.wait_closed()


if __name__ == "__main__":
    unittest.main()
