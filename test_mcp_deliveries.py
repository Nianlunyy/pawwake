"""Unit tests for cross-client MCP deliveries inbox, MCP tool, routes, and partition cache safety."""

import asyncio
import json
import unittest
from datetime import datetime, timezone
from unittest.mock import AsyncMock, patch

import mcp_server
import partition_engine
import shared
from db import conversations as db_conversations
from db import deliveries as db_deliveries
from db import memories as db_memories
from routes import deliveries as deliveries_routes
from routes import heartbeat as heartbeat_routes


class _FakeConn:
    def __init__(self, store: dict):
        self.store = store
        self.executed: list[tuple[str, tuple]] = []

    async def execute(self, sql, *args):
        self.executed.append((sql, args))
        if "DELETE FROM mcp_deliveries WHERE id = $1" in sql:
            did = args[0]
            if did in self.store["rows"]:
                del self.store["rows"][did]
                return "DELETE 1"
            return "DELETE 0"
        return "OK"

    async def fetchrow(self, sql, *args):
        self.executed.append((sql, args))
        if "WHERE content_hash = $1" in sql:
            chash = args[0]
            for row in reversed(list(self.store["rows"].values())):
                if row["content_hash"] == chash:
                    return dict(row)
            return None
        if "INSERT INTO mcp_deliveries" in sql:
            self.store["seq"] += 1
            now = datetime(2026, 12, 1, 3, 30, 0, tzinfo=timezone.utc)
            row = {
                "id": self.store["seq"],
                "title": args[0],
                "brief": args[1],
                "full_content": args[2],
                "tags": json.loads(args[3]),
                "source": args[4],
                "mode": args[5],
                "status": "unread",
                "content_hash": args[6],
                "target_session_id": args[7],
                "injected_message_id": None,
                "saved_memory_id": None,
                "created_at": now,
                "updated_at": now,
            }
            self.store["rows"][row["id"]] = row
            return dict(row)
        if "SELECT * FROM mcp_deliveries WHERE id = $1" in sql:
            row = self.store["rows"].get(args[0])
            return dict(row) if row else None
        if "UPDATE mcp_deliveries" in sql:
            did = args[-1]
            row = self.store["rows"].get(did)
            if not row:
                return None
            # Parse "col = $i" assignments
            set_part = sql.split("SET", 1)[1].split("WHERE", 1)[0]
            for clause in set_part.split(","):
                clause = clause.strip()
                if "=" not in clause or clause.startswith("updated_at"):
                    continue
                col, placeholder = [p.strip() for p in clause.split("=", 1)]
                idx_str = placeholder.split("::")[0].lstrip("$")
                val = args[int(idx_str) - 1]
                if col == "tags" and isinstance(val, str):
                    val = json.loads(val)
                row[col] = val
            row["updated_at"] = datetime(2026, 12, 1, 3, 35, 0, tzinfo=timezone.utc)
            return dict(row)
        return None

    async def fetch(self, sql, *args):
        self.executed.append((sql, args))
        rows = sorted(
            self.store["rows"].values(),
            key=lambda r: (r["created_at"], r["id"]),
            reverse=True,
        )
        if "WHERE status != 'archived'" in sql:
            rows = [r for r in rows if r["status"] != "archived"]
            lim, off = args[0], args[1]
        elif "WHERE status = $1" in sql:
            rows = [r for r in rows if r["status"] == args[0]]
            lim, off = args[1], args[2]
        else:
            lim, off = args[0], args[1]
        return [dict(r) for r in rows[off : off + lim]]

    async def fetchval(self, sql, *args):
        self.executed.append((sql, args))
        if "WHERE status = 'unread'" in sql:
            return sum(1 for r in self.store["rows"].values() if r["status"] == "unread")
        if "WHERE status != 'archived'" in sql:
            return sum(1 for r in self.store["rows"].values() if r["status"] != "archived")
        if "WHERE status = $1" in sql:
            return sum(1 for r in self.store["rows"].values() if r["status"] == args[0])
        return len(self.store["rows"])


class _FakePool:
    def __init__(self):
        self.store = {"seq": 0, "rows": {}}
        self.conn = _FakeConn(self.store)

    def acquire(self):
        conn = self.conn

        class _Ctx:
            async def __aenter__(self):
                return conn

            async def __aexit__(self, exc_type, exc, tb):
                return False

        return _Ctx()


class TestMcpDeliveries(unittest.TestCase):
    def setUp(self):
        db_deliveries.reset_table_ready_cache()

    def test_mcp_tool_registered_and_inbox_dedupe(self):
        async def _run():
            tools = await mcp_server.server.list_tools()
            tool_names = [t.name for t in tools]
            self.assertIn("deliver_to_frontend", tool_names)

            fake_pool = _FakePool()
            with patch.object(shared, "DATABASE_ENABLED", True), \
                 patch.object(db_deliveries.db_core, "get_pool", new=AsyncMock(return_value=fake_pool)):
                res1 = await mcp_server.deliver_to_frontend(
                    title="周末旅行方案",
                    brief="确定去杭州两日游，住西湖边，重点看灵隐寺和九溪。",
                    full_content="完整攻略：Day1 灵隐寺... Day2 九溪十八涧...",
                    tags=["旅行", "攻略"],
                )
                self.assertEqual(res1["status"], "delivered_to_inbox")
                self.assertEqual(res1["delivery"]["status"], "unread")
                self.assertEqual(res1["delivery"]["tags"], ["旅行", "攻略"])

                # 60 秒内重复投递自动去重
                res2 = await mcp_server.deliver_to_frontend(
                    title="周末旅行方案",
                    brief="确定去杭州两日游，住西湖边，重点看灵隐寺和九溪。",
                    full_content="完整攻略：Day1 灵隐寺... Day2 九溪十八涧...",
                )
                self.assertEqual(res2["status"], "duplicate")
                self.assertEqual(res2["delivery"]["id"], res1["delivery"]["id"])

        asyncio.run(_run())

    def test_mcp_tool_chat_mode_injects_double_layer_capsule(self):
        async def _run():
            fake_pool = _FakePool()
            saved_calls = []

            async def fake_save_message(session_id, role, content, model="", metadata=None, **kwargs):
                saved_calls.append({
                    "session_id": session_id,
                    "role": role,
                    "content": content,
                    "model": model,
                    **kwargs,
                })
                return 777

            with patch.object(shared, "DATABASE_ENABLED", True), \
                 patch.object(shared, "get_active_session_id", return_value="s-main"), \
                 patch.object(db_deliveries.db_core, "get_pool", new=AsyncMock(return_value=fake_pool)), \
                 patch.object(db_conversations, "save_message", side_effect=fake_save_message):
                res = await mcp_server.deliver_to_frontend(
                    title="接口改造结论",
                    brief="决定采用双层瘦身胶囊，content只放200字摘要。",
                    full_content="很长的完整讨论记录与代码细节……" * 20,
                    mode="chat",
                )
                self.assertEqual(res["status"], "delivered_to_chat")
                self.assertEqual(res["injected_message_id"], 777)
                self.assertEqual(res["target_session_id"], "s-main")
                self.assertEqual(res["delivery"]["status"], "applied")

                self.assertEqual(len(saved_calls), 1)
                call = saved_calls[0]
                self.assertEqual(call["role"], "assistant")
                self.assertEqual(call["message_type"], "mcp_handoff")
                self.assertTrue(call["skip_memory_extract"])
                self.assertEqual(call["content"], "决定采用双层瘦身胶囊，content只放200字摘要。")
                self.assertIn("很长的完整讨论记录", call["proactive_meta"]["full_content"])

        asyncio.run(_run())

    def test_routes_edit_inject_save_memory_and_heartbeat_piggyback(self):
        async def _run():
            fake_pool = _FakePool()
            with patch.object(shared, "DATABASE_ENABLED", True), \
                 patch.object(shared, "MEMORY_ENABLED", True), \
                 patch.object(shared, "get_active_session_id", return_value="s-main"), \
                 patch.object(db_deliveries.db_core, "get_pool", new=AsyncMock(return_value=fake_pool)), \
                 patch.object(db_conversations, "save_message", new=AsyncMock(return_value=888)), \
                 patch.object(db_memories, "save_memory", new=AsyncMock(return_value=321)) as mock_save_mem:
                created = await db_deliveries.create_delivery(
                    title="初版标题",
                    brief="官端写错的一句摘要",
                    full_content="完整原文",
                )
                did = created["delivery"]["id"]

                # 1) 心跳增量同步顺手捎带 unread_deliveries_count
                with patch.object(heartbeat_routes.heartbeat_service, "resolve_target_session_id", new=AsyncMock(return_value="s-main")), \
                     patch.object(db_conversations, "get_proactive_messages_since", new=AsyncMock(return_value=[])):
                    sync_resp = await heartbeat_routes.api_proactive_messages(after_id=0)
                    self.assertEqual(sync_resp["unread_deliveries_count"], 1)

                # 2) 用户在前端手动修改标题与摘要
                upd = await deliveries_routes.api_update_delivery(
                    did,
                    {"title": "修正后标题", "brief": "用户改对后的摘要"},
                )
                self.assertEqual(upd["status"], "ok")
                self.assertEqual(upd["delivery"]["title"], "修正后标题")
                self.assertEqual(upd["delivery"]["brief"], "用户改对后的摘要")

                # 3) 转存为非 pinned 记忆（使用修正后的 brief）
                mem_res = await deliveries_routes.api_save_delivery_to_memory(did, {"importance": 6})
                self.assertEqual(mem_res["memory_id"], 321)
                mock_save_mem.assert_awaited_once()
                self.assertEqual(mock_save_mem.await_args.kwargs["content"], "用户改对后的摘要")
                self.assertEqual(mock_save_mem.await_args.kwargs["title"], "修正后标题")

                # 4) 注入主对话胶囊
                inj = await deliveries_routes.api_inject_delivery(did, {})
                self.assertEqual(inj["status"], "ok")
                self.assertEqual(inj["message"]["message_type"], "mcp_handoff")
                self.assertEqual(inj["message"]["content"], "用户改对后的摘要")
                self.assertEqual(inj["unread_count"], 0)

                # 5) 删除
                del_res = await deliveries_routes.api_delete_delivery(did)
                self.assertTrue(del_res["deleted"])

        asyncio.run(_run())

    def test_partition_engine_mcp_handoff_cache_safety(self):
        handoff_msg = {
            "role": "assistant",
            "content": "这是200字精简摘要。",
            "message_type": "mcp_handoff",
            "proactive_meta": {"title": "周末计划", "full_content": "超长原文不应发给上游"},
            "created_at": datetime(2026, 12, 1, 3, 0, 0, tzinfo=timezone.utc),
        }
        user_msg = {"role": "user", "content": "早上好", "message_type": "normal"}
        asst_msg = {"role": "assistant", "content": "早安", "message_type": "normal"}

        # 1) 不增加逻辑轮数
        rounds = partition_engine.group_by_rounds([user_msg, asst_msg, handoff_msg])
        self.assertEqual(len(rounds), 1)

        # 2) B 区保留并加确定性绝对场景头，且不泄漏 full_content
        b_zone = partition_engine._prepare_zone_messages(
            [user_msg, asst_msg, handoff_msg],
            drop_proactive_events=False,
        )
        self.assertEqual(len(b_zone), 2)  # user + merged assistant
        self.assertIn("从 Gemini 官端打包同步过来的对话摘要《周末计划》", b_zone[1]["content"])
        self.assertIn("这是200字精简摘要。", b_zone[1]["content"])
        self.assertNotIn("超长原文不应发给上游", b_zone[1]["content"])

        # 3) 滚入 A 区时自动剥离，不长期占上下文与摘要
        a_zone = partition_engine._prepare_zone_messages(
            [user_msg, asst_msg, handoff_msg],
            drop_proactive_events=True,
        )
        self.assertEqual(len(a_zone), 2)
        self.assertEqual(a_zone[1]["content"], "早安")


if __name__ == "__main__":
    unittest.main()
