"""
test_upstream_432_merge.py:
验证 Pawwake 4.3.2 移植能力：
1. Vertex/常规流式通道：客户端收到终止帧（finish_reason / [DONE]）后立刻断连，
   仍完整执行对话落库/记忆提取、seen 标记、Token 统计与到期提醒送达结算。
2. Vertex/常规流式通道：finish_reason 后延迟到达的尾帧 usage 与 [DONE] 均被捕获并透传。
3. Vertex/常规流式通道：客户端在收到终止帧前中途断连，不落库、不记 seen，提醒交回重试。
4. AGY 云端盒子流式通道：客户端收到 finish_reason: stop 瞬间断连（甚至未消费 [DONE]），
   仍完整执行对话落库/记忆提取（含 assistant_usage、wake_alarm_spec）、seen 标记与提醒结算。
5. 回收站同名对话线冲突提示：新建 / 重命名对话线命中回收站软删线时返回明确提示。
"""

import asyncio
import json
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import agy_bridge
import routes.chat as chat_routes
import routes.partition as partition_routes
import shared


class _FakeStreamResponse:
    def __init__(self, chunks, status_code=200, delays=None):
        self._chunks = chunks
        self.status_code = status_code
        self.headers = {"content-type": "text/event-stream"}
        self._delays = delays or {}
        self.closed = False

    async def aiter_bytes(self):
        for idx, chunk in enumerate(self._chunks):
            delay = self._delays.get(idx, 0)
            if delay:
                await asyncio.sleep(delay)
            yield chunk
            await asyncio.sleep(0)

    async def aclose(self):
        self.closed = True


class _DummyRequest:
    def __init__(self, body: dict, headers: dict = None):
        self._body = body
        self.headers = headers or {}

    async def json(self):
        return self._body


class TestResilientStreamFinalization(unittest.IsolatedAsyncioTestCase):
    async def test_vertex_early_disconnect_after_done_still_persists_and_settles(self):
        chunks = [
            b'data: {"choices":[{"delta":{"content":"\xe6\x99\x9a\xe5\xae\x89\xe9\x98\xbf\xe7\x8b\xb8"}}]}\n\n',
            b'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":100,"completion_tokens":20,"total_tokens":120}}\n\n',
            b"data: [DONE]\n\n",
        ]
        fake_resp = _FakeStreamResponse(chunks)

        async def _fake_retry(*args, **kwargs):
            return fake_resp, 0

        mem_bg_mock = AsyncMock()
        seen_mock = AsyncMock()
        token_mock = AsyncMock()
        deliver_mock = AsyncMock(return_value=1)
        release_mock = AsyncMock()

        stream_state = chat_routes._new_stream_state()
        pending_claims = [{"id": 7, "lease_until": "2026-12-17T19:10:00Z"}]

        with patch.object(shared, "is_vertex_endpoint", return_value=False), \
             patch.object(shared, "DATABASE_ENABLED", True), \
             patch.object(shared, "conversation_persistence_enabled", return_value=True), \
             patch.object(chat_routes, "_send_stream_with_429_retry", side_effect=_fake_retry), \
             patch.object(chat_routes, "_mark_pending_seen", seen_mock), \
             patch.object(chat_routes.db_conversations, "save_token_usage", token_mock), \
             patch.object(chat_routes.db_memories, "mark_reminders_delivered", deliver_mock), \
             patch.object(chat_routes.db_memories, "release_reminder_claims", release_mock), \
             patch.object(chat_routes.memory_pipeline, "process_memories_background", mem_bg_mock):
            gen = chat_routes.stream_and_capture(
                headers={},
                body={"model": "google/gemini-4-neon", "messages": [{"role": "user", "content": "晚安"}], "stream": True},
                session_id="s-early-1",
                user_message="晚安",
                model="google/gemini-4-neon",
                skip_conversation_log=False,
                pending_fragment_ids=[11],
                pending_memory_ids=[22],
                pending_reminder_claims=pending_claims,
                req_id="ed01",
                stream_state=stream_state,
            )
            # 客户端收到 finish_reason 这一帧后立刻断开连接（连 [DONE] 都不等）
            got_finish = False
            async for raw in gen:
                if b'"finish_reason":"stop"' in raw:
                    got_finish = True
                    break
            self.assertTrue(got_finish)
            await chat_routes._close_stream_and_release(gen, pending_claims, None, stream_state)
            await asyncio.sleep(0.05)

        seen_mock.assert_awaited_once_with("s-early-1", [11], [22])
        token_mock.assert_awaited_once_with("s-early-1", "google/gemini-4-neon", 100, 20, 120)
        deliver_mock.assert_awaited_once()
        release_mock.assert_not_awaited()
        mem_bg_mock.assert_awaited_once()
        call_args = mem_bg_mock.await_args
        self.assertEqual(call_args.args[0], "s-early-1")
        self.assertEqual(call_args.args[1], "晚安")
        self.assertEqual(call_args.args[2], "晚安阿狸")
        self.assertEqual(call_args.kwargs["assistant_usage"]["total_tokens"], 120)

    async def test_vertex_trailing_usage_after_finish_reason_is_captured_and_forwarded(self):
        chunks = [
            b'data: {"choices":[{"delta":{"content":"\xe5\x9c\xa8\xe5\x91\xa2"}}]}\n\n',
            b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n',
            b'data: {"choices":[],"usage":{"prompt_tokens":80,"completion_tokens":15,"total_tokens":95}}\n\n',
            b"data: [DONE]\n\n",
        ]
        # 尾帧 usage 稍微延迟 30ms 到达（在 2s 缓冲期内）
        fake_resp = _FakeStreamResponse(chunks, delays={2: 0.03})

        async def _fake_retry(*args, **kwargs):
            return fake_resp, 0

        mem_bg_mock = AsyncMock()
        token_mock = AsyncMock()
        stream_state = chat_routes._new_stream_state()

        with patch.object(shared, "is_vertex_endpoint", return_value=False), \
             patch.object(shared, "DATABASE_ENABLED", True), \
             patch.object(shared, "conversation_persistence_enabled", return_value=True), \
             patch.object(chat_routes, "_send_stream_with_429_retry", side_effect=_fake_retry), \
             patch.object(chat_routes, "_mark_pending_seen", AsyncMock()), \
             patch.object(chat_routes.db_conversations, "save_token_usage", token_mock), \
             patch.object(chat_routes.memory_pipeline, "process_memories_background", mem_bg_mock):
            gen = chat_routes.stream_and_capture(
                headers={},
                body={"model": "google/gemini-4-neon", "messages": [{"role": "user", "content": "在吗"}], "stream": True},
                session_id="s-tail-2",
                user_message="在吗",
                model="google/gemini-4-neon",
                skip_conversation_log=False,
                req_id="tl02",
                stream_state=stream_state,
            )
            received = b"".join([part async for part in gen])
            await asyncio.sleep(0.05)

        self.assertIn(b'"total_tokens":95', received)
        self.assertIn(b"data: [DONE]", received)
        token_mock.assert_awaited_once_with("s-tail-2", "google/gemini-4-neon", 80, 15, 95)
        mem_bg_mock.assert_awaited_once()
        self.assertEqual(mem_bg_mock.await_args.kwargs["assistant_usage"]["total_tokens"], 95)

    async def test_vertex_mid_stream_disconnect_does_not_persist_and_releases_reminders(self):
        chunks = [
            b'data: {"choices":[{"delta":{"content":"\xe8\xaf\xb4\xe4\xb8\x80\xe5\x8d\x8a"}}]}\n\n',
            b'data: {"choices":[{"delta":{"content":"\xe5\x90\x8e\xe5\x8d\x8a\xe5\x8f\xa5"},"finish_reason":"stop"}]}\n\n',
            b"data: [DONE]\n\n",
        ]
        fake_resp = _FakeStreamResponse(chunks, delays={1: 0.2})

        async def _fake_retry(*args, **kwargs):
            return fake_resp, 0

        mem_bg_mock = AsyncMock()
        seen_mock = AsyncMock()
        deliver_mock = AsyncMock(return_value=1)
        release_mock = AsyncMock()
        stream_state = chat_routes._new_stream_state()
        pending_claims = [{"id": 9, "lease_until": "2026-12-17T19:10:00Z"}]

        with patch.object(shared, "is_vertex_endpoint", return_value=False), \
             patch.object(shared, "DATABASE_ENABLED", True), \
             patch.object(shared, "conversation_persistence_enabled", return_value=True), \
             patch.object(chat_routes, "_send_stream_with_429_retry", side_effect=_fake_retry), \
             patch.object(chat_routes, "_mark_pending_seen", seen_mock), \
             patch.object(chat_routes.db_memories, "mark_reminders_delivered", deliver_mock), \
             patch.object(chat_routes.db_memories, "release_reminder_claims", release_mock), \
             patch.object(chat_routes.memory_pipeline, "process_memories_background", mem_bg_mock):
            gen = chat_routes.stream_and_capture(
                headers={},
                body={"model": "google/gemini-4-neon", "messages": [{"role": "user", "content": "讲个故事"}], "stream": True},
                session_id="s-mid-3",
                user_message="讲个故事",
                model="google/gemini-4-neon",
                skip_conversation_log=False,
                pending_fragment_ids=[33],
                pending_reminder_claims=pending_claims,
                req_id="md03",
                stream_state=stream_state,
            )
            first = await gen.__anext__()
            self.assertIn(b"\xe8\xaf\xb4\xe4\xb8\x80\xe5\x8d\x8a", first)
            await chat_routes._close_stream_and_release(gen, pending_claims, None, stream_state)
            await asyncio.sleep(0.05)

        seen_mock.assert_not_awaited()
        mem_bg_mock.assert_not_awaited()
        deliver_mock.assert_not_awaited()
        release_mock.assert_awaited_once()

    async def test_agy_early_disconnect_on_finish_reason_still_persists_and_settles(self):
        async def _fake_stream_turn_events(payload, user_message="", result_out=None):
            yield ("thought", "想一下怎么哄阿狸")
            yield ("text", "阿狸今天辛苦啦")
            if isinstance(result_out, dict):
                result_out["assistant_msg"] = "阿狸今天辛苦啦"
                result_out["assistant_reasoning"] = "想一下怎么哄阿狸"
            yield ("done", {"prompt_tokens": 200, "completion_tokens": 30, "total_tokens": 230})

        mem_bg_mock = AsyncMock()
        seen_mock = AsyncMock()
        token_mock = AsyncMock()
        deliver_mock = AsyncMock(return_value=1)
        release_mock = AsyncMock()
        pending_claims = [{"id": 15, "lease_until": "2026-12-17T19:10:00Z"}]

        req = _DummyRequest(
            {
                "model": "google/agy/gemini-4-carbon-medium",
                "user": "s-agy-4",
                "messages": [{"role": "user", "content": "今天好累"}],
                "stream": True,
            },
        )

        with patch.object(agy_bridge.hub, "is_online", return_value=True), \
             patch.object(agy_bridge.hub, "stream_turn_events", side_effect=_fake_stream_turn_events), \
             patch.object(shared, "DATABASE_ENABLED", True), \
             patch.object(shared, "MEMORY_ENABLED", False), \
             patch.object(shared, "CONVERSATION_RECALL_ENABLED", False), \
             patch.object(shared, "CACHE_PARTITION_ENABLED", False), \
             patch.object(shared, "conversation_persistence_enabled", return_value=True), \
             patch.object(chat_routes, "_mark_pending_seen", seen_mock), \
             patch.object(chat_routes.db_conversations, "save_token_usage", token_mock), \
             patch.object(chat_routes.db_memories, "mark_reminders_delivered", deliver_mock), \
             patch.object(chat_routes.db_memories, "release_reminder_claims", release_mock), \
             patch.object(chat_routes.memory_pipeline, "process_memories_background", mem_bg_mock), \
             patch.object(chat_routes, "_resolve_secret_hand_hint_for_chat", AsyncMock(return_value=("", None))):
            resp = await chat_routes._chat_completions_inner(req, pending_claims)
            # 模拟客户端在收到 finish_reason: stop 瞬间立即断开（不等 data: [DONE]）
            saw_finish = False
            async for chunk in resp.body_iterator:
                if b'"finish_reason": "stop"' in chunk or b'"finish_reason":"stop"' in chunk:
                    saw_finish = True
                    break
            self.assertTrue(saw_finish)
            # 触发 Starlette 的 BackgroundTask（_close_stream_and_release）
            await resp.background()
            await asyncio.sleep(0.05)

        seen_mock.assert_awaited_once()
        token_mock.assert_awaited_once()
        tok_args = token_mock.await_args.args
        self.assertEqual(tok_args[1:], ("google/agy/gemini-4-carbon-medium", 200, 30, 230))
        deliver_mock.assert_awaited_once()
        release_mock.assert_not_awaited()
        mem_bg_mock.assert_awaited_once()
        call_args = mem_bg_mock.await_args
        self.assertEqual(call_args.args[0], tok_args[0])
        self.assertEqual(call_args.args[1], "今天好累")
        self.assertEqual(call_args.args[2], "阿狸今天辛苦啦")
        self.assertEqual(call_args.kwargs["assistant_reasoning"], "想一下怎么哄阿狸")
        self.assertEqual(call_args.kwargs["assistant_usage"]["total_tokens"], 230)


class TestRecycleBinThreadConflict(unittest.IsolatedAsyncioTestCase):
    async def test_create_thread_reports_recycle_bin_conflict(self):
        req = _DummyRequest({"session_id": "old-thread"})
        with patch.object(
            partition_routes.db_conversations,
            "get_session_name_conflict",
            AsyncMock(return_value="recycle_bin"),
        ):
            res = await partition_routes.api_create_thread(req)
        self.assertIn("回收站", res["error"])
        self.assertIn("old-thread", res["error"])

    async def test_create_thread_reports_existing_conflict(self):
        req = _DummyRequest({"session_id": "active-thread"})
        with patch.object(
            partition_routes.db_conversations,
            "get_session_name_conflict",
            AsyncMock(return_value="exists"),
        ):
            res = await partition_routes.api_create_thread(req)
        self.assertEqual(res["error"], "对话线 'active-thread' 已存在")

    async def test_rename_thread_reports_recycle_bin_conflict(self):
        req = _DummyRequest({"old_id": "t1", "new_id": "deleted-thread"})
        rename_mock = AsyncMock(return_value=True)
        with patch.object(
            partition_routes.db_conversations,
            "get_session_name_conflict",
            AsyncMock(return_value="recycle_bin"),
        ), patch.object(partition_routes.db_conversations, "rename_session_id", rename_mock):
            res = await partition_routes.api_rename_thread(req)
        self.assertIn("回收站", res["error"])
        rename_mock.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
