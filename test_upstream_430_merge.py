"""Tests for upstream Pawwake 4.3.0 merge (event IDs, superseded revisions, slim read_memory_source)."""

import asyncio
import inspect
import json
import os
import subprocess
import sys
import unittest
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import agy_bridge
import mcp_server
import memory_extractor
import shared
from db import conversations as db_conversations
from db import memories as db_memories


class _AcquireCtx:
    def __init__(self, conn):
        self.conn = conn

    async def __aenter__(self):
        return self.conn

    async def __aexit__(self, exc_type, exc, tb):
        return False


class _TxCtx:
    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False


class _FakePool:
    def __init__(self, conn):
        self.conn = conn

    def acquire(self):
        return _AcquireCtx(self.conn)


class TestMemoryExtractorEventProvenance(unittest.TestCase):
    def test_format_conversation_maps_event_and_message_ids(self):
        items = [
            {"role": "user", "content": "hi", "source_id": 10, "source_event_id": "evt-10"},
            {"role": "assistant", "content": "hello", "source_id": 11, "source_event_id": None},
        ]
        text, ref_map = memory_extractor._format_conversation(items)
        self.assertIn("[证据#1] 阿狸: hi", text)
        self.assertIn("[证据#2] 阿澈: hello", text)
        self.assertEqual(ref_map[1], {"message_id": 10, "event_id": "evt-10"})
        self.assertEqual(ref_map[2], {"message_id": 11, "event_id": None})

    def test_extract_memories_mixed_event_refs_clears_source_event_ids(self):
        messages = [
            {"role": "user", "content": "喜欢抹茶", "_source_message_id": 1, "_source_event_id": "evt-1"},
            {"role": "assistant", "content": "记下了", "_source_message_id": 2},
        ]
        llm_payload = [
            {
                "content": "喜欢抹茶",
                "importance": 6,
                "action": "new",
                "candidate_id": None,
                "remind_at": None,
                "source_refs": [1],
            },
            {
                "content": "混合来源记忆",
                "importance": 5,
                "action": "new",
                "candidate_id": None,
                "remind_at": None,
                "source_refs": [1, 2],
            },
        ]
        fake_resp = MagicMock()
        fake_resp.status_code = 200
        fake_resp.json.return_value = {
            "choices": [{"message": {"content": json.dumps(llm_payload, ensure_ascii=False)}, "finish_reason": "stop"}]
        }

        with patch.object(memory_extractor, "get_memory_api_key", return_value="test-key"), \
             patch.object(memory_extractor, "MEMORY_MODEL", "test-model"), \
             patch.object(shared, "post_chat_completion", new=AsyncMock(return_value=fake_resp)):
            result = asyncio.run(memory_extractor.extract_memories(messages))

        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["source_event_ids"], ["evt-1"])
        self.assertTrue(result[0]["source_refs_complete"])
        self.assertEqual(result[1]["source_message_ids"], [1, 2])
        self.assertIsNone(result[1]["source_event_ids"])
        self.assertFalse(result[1]["source_refs_complete"])


class TestSlimReadMemorySource(unittest.TestCase):
    def test_read_memory_source_caps_sources_filters_roles_and_truncates(self):
        source_ids = ["evt-1", "evt-2", "evt-3", "evt-4", "evt-5"]
        long_source = ("前面是很长的铺垫。" * 250) + "关键线索是草莓蛋糕。" + ("后面是很长的收尾。" * 250)
        long_neighbor = "邻近消息填充文本。" * 150
        self.assertGreater(len(long_source), 4000)
        self.assertGreater(len(long_neighbor), 1000)

        captured_sqls = []

        class _FakeConn:
            async def fetchrow(self, sql, *args):
                return {
                    "id": 42,
                    "content": "她喜欢草莓蛋糕",
                    "source_session": "s1",
                    "source_event_ids": source_ids,
                    "source_refs_complete": True,
                }

            async def fetch(self, sql, *args):
                captured_sqls.append(sql)
                if "WHERE event_id = ANY" in sql:
                    return [{"event_id": eid, "session_id": "s1"} for eid in args[0]]
                eid = args[1]
                return [
                    {
                        "event_id": f"{eid}-prev",
                        "session_id": "s1",
                        "role": "user",
                        "content": long_neighbor,
                        "model": "",
                        "created_at": datetime.now(timezone.utc),
                        "archived": False,
                        "deletion_scope": None,
                        "supersedes_event_id": None,
                        "is_source": False,
                    },
                    {
                        "event_id": eid,
                        "session_id": "s1",
                        "role": "user",
                        "content": long_source,
                        "model": "",
                        "created_at": datetime.now(timezone.utc),
                        "archived": False,
                        "deletion_scope": None,
                        "supersedes_event_id": None,
                        "is_source": True,
                    },
                ]

        fake_pool = _FakePool(_FakeConn())
        with patch.object(db_memories.db_core, "get_pool", new=AsyncMock(return_value=fake_pool)):
            res = asyncio.run(db_memories.read_memory_source(42, window=1, max_sources=3))

        self.assertEqual(len(res["contexts"]), 3)
        self.assertEqual(res["omitted_source_count"], 2)
        self.assertFalse(res["source_refs_complete"])
        self.assertTrue(any("role IN ('user', 'assistant')" in s for s in captured_sqls))

        first_msgs = res["contexts"][0]["messages"]
        neighbor_msg, source_msg = first_msgs[0], first_msgs[1]
        self.assertTrue(neighbor_msg["truncated"])
        self.assertLessEqual(len(neighbor_msg["content"]), 505)
        self.assertTrue(source_msg["truncated"])
        self.assertLessEqual(len(source_msg["content"]), 2010)
        self.assertIn("草莓蛋糕", source_msg["content"])


class TestReadMemorySourceGating(unittest.TestCase):
    def test_default_window_is_three(self):
        self.assertEqual(inspect.signature(mcp_server.read_memory_source).parameters["window"].default, 3)
        self.assertEqual(inspect.signature(db_memories.read_memory_source).parameters["window"].default, 3)

    def test_enabled_by_default_when_memory_enabled(self):
        env = dict(os.environ, MEMORY_ENABLED="true", DATABASE_ENABLED="true")
        env.pop("READ_MEMORY_SOURCE_ENABLED", None)
        out = subprocess.check_output(
            [
                sys.executable,
                "-c",
                (
                    "import asyncio, json, shared, agy_bridge, mcp_server; "
                    "tools = [t.name for t in asyncio.run(mcp_server.server.list_tools())]; "
                    "print(json.dumps({'flag': shared.READ_MEMORY_SOURCE_ENABLED, "
                    "'agy': 'read_memory_source' in agy_bridge.PAWWAKE_MCP_TOOLS, "
                    "'mcp': 'read_memory_source' in tools}))"
                ),
            ],
            env=env,
            text=True,
        )
        data = json.loads(out.strip().splitlines()[-1])
        self.assertTrue(data["flag"])
        self.assertTrue(data["agy"])
        self.assertTrue(data["mcp"])


class TestUpdateLastAssistantMessage(unittest.TestCase):
    def _run_with_row(self, row, new_id=99):
        executed = []

        class _FakeConn:
            def transaction(self):
                return _TxCtx()

            async def fetchrow(self, sql, *args):
                executed.append((sql, args))
                if "FOR UPDATE" in sql:
                    return row
                return {"id": new_id}

            async def execute(self, sql, *args):
                executed.append((sql, args))
                return "UPDATE 1"

        fake_pool = _FakePool(_FakeConn())
        with patch.object(db_conversations.db_core, "get_pool", new=AsyncMock(return_value=fake_pool)), \
             patch.object(db_conversations.shared, "CONVERSATION_RECALL_ENABLED", False):
            res = asyncio.run(
                db_conversations.update_last_assistant_message(
                    "s1", "revised reply", "gpt-test", metadata='{"k": 1}', event_id="evt-new"
                )
            )
        return res, executed

    def test_returns_none_if_latest_is_user_or_proactive_chat(self):
        res_user, exec_user = self._run_with_row({
            "id": 10, "event_id": "evt-10", "role": "user", "metadata": None,
            "created_at": datetime.now(timezone.utc), "message_type": "normal",
            "proactive_meta": None, "skip_memory_extract": False, "memory_extracted": False,
        })
        self.assertIsNone(res_user)
        self.assertEqual(len(exec_user), 1)

        res_proactive, exec_proactive = self._run_with_row({
            "id": 11, "event_id": "evt-11", "role": "assistant", "metadata": None,
            "created_at": datetime.now(timezone.utc), "message_type": "proactive_chat",
            "proactive_meta": None, "skip_memory_extract": False, "memory_extracted": False,
        })
        self.assertIsNone(res_proactive)
        self.assertEqual(len(exec_proactive), 1)

    def test_appends_revision_carrying_message_type_and_supersedes_old(self):
        res, executed = self._run_with_row({
            "id": 12, "event_id": "evt-12", "role": "assistant", "metadata": '{"old": true}',
            "created_at": datetime.now(timezone.utc), "message_type": "normal",
            "proactive_meta": None, "skip_memory_extract": False, "memory_extracted": True,
        }, new_id=88)
        self.assertEqual(res, 88)
        insert_sql, insert_args = executed[1]
        self.assertIn("INSERT INTO conversations", insert_sql)
        self.assertIn("message_type", insert_sql)
        self.assertIn("supersedes_event_id", insert_sql)
        self.assertIn("evt-12", insert_args)
        self.assertIn('{"k": 1}', insert_args)
        update_sql, update_args = executed[2]
        self.assertIn("deletion_scope = 'superseded'", update_sql)
        self.assertEqual(update_args, (12,))


if __name__ == "__main__":
    unittest.main()
