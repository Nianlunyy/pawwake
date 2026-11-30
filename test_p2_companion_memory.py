"""Comprehensive unit tests for P2 companion memory enhancements:
- Heartbeat spontaneous perception drift (15%~20% probability, optional ignore wording, alarm exclusion)
- Main AI protected authored memories (E-axis shield against auto-supersede & consolidation)
- Cross-day recall witness count for core candidates
- Gentle soft-archival fading of stale low-importance fragments
"""

import unittest
from datetime import date, datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import heartbeat_service
import mcp_server
import memory_consolidator
import shared
from db import memories as db_memories


class TestHeartbeatPerceptionDrift(unittest.IsolatedAsyncioTestCase):
    def test_default_perception_probability_is_within_15_to_20_percent(self):
        self.assertGreaterEqual(shared.HEARTBEAT_PERCEPTION_PROBABILITY, 0.15)
        self.assertLessEqual(shared.HEARTBEAT_PERCEPTION_PROBABILITY, 0.20)

    def test_tail_note_includes_optional_ignore_guidance_when_perception_present(self):
        now_local = datetime(2026, 11, 30, 22, 30, tzinfo=timezone(timedelta(hours=8)))
        mem = {
            "id": 77,
            "content": "上次我们在玄武湖边吹晚风，她说很喜欢桂花的香味。" + ("x" * 220),
            "event_date": date(2026, 10, 12),
        }
        note = heartbeat_service.build_heartbeat_tail_note(
            now_local,
            95.0,
            perception_memory=mem,
        )
        self.assertIn("仅供心绪参考，若与当下问候氛围不合请直接忽略，无需强行提及", note)
        self.assertIn("[2026-10-12]", note)
        self.assertIn("玄武湖边吹晚风", note)
        # 截断至 200 字以内
        self.assertIn("…", note)

    def test_tail_note_omits_perception_when_none(self):
        now_local = datetime(2026, 11, 30, 14, 0, tzinfo=timezone(timedelta(hours=8)))
        note = heartbeat_service.build_heartbeat_tail_note(now_local, 60.0)
        self.assertNotIn("心绪闪念参考", note)

    async def test_pick_spontaneous_perception_memory_respects_60_40_and_night(self):
        mock_conn = MagicMock()
        mock_conn.fetchrow = AsyncMock(return_value={
            "id": 15,
            "content": "一起看深夜老电影",
            "importance": 8,
            "layer": 2,
            "event_date": date(2026, 9, 20),
            "created_at": datetime(2026, 9, 20, 14, 0, tzinfo=timezone.utc),
            "is_protected": True,
        })
        mock_pool = MagicMock()
        ctx = MagicMock()
        ctx.__aenter__ = AsyncMock(return_value=mock_conn)
        ctx.__aexit__ = AsyncMock(return_value=None)
        mock_pool.acquire = MagicMock(return_value=ctx)

        class _FixedRng:
            def __init__(self, val):
                self._val = val

            def random(self):
                return self._val

        with patch("db.core.get_pool", new_callable=AsyncMock, return_value=mock_pool):
            high_res = await db_memories.pick_spontaneous_perception_memory(
                is_night=True, rng=_FixedRng(0.2)
            )
            self.assertEqual(high_res["id"], 15)
            self.assertEqual(high_res["pool"], "high_importance")
            sql_high = mock_conn.fetchrow.call_args[0][0]
            self.assertIn("COALESCE(is_pinned, FALSE) = FALSE", sql_high)
            self.assertIn("COALESCE(is_protected, FALSE) DESC", sql_high)

            drift_res = await db_memories.pick_spontaneous_perception_memory(
                is_night=False, rng=_FixedRng(0.85)
            )
            self.assertEqual(drift_res["pool"], "drift")


class TestProtectedAuthoredMemoryAndWitnessAndFade(unittest.IsolatedAsyncioTestCase):
    async def test_mcp_add_memory_with_is_protected_sets_assistant_authorship(self):
        with patch.object(shared, "DATABASE_ENABLED", True), \
             patch.object(shared, "MEMORY_ENABLED", True), \
             patch("db.memories.check_duplicate_memory", new_callable=AsyncMock, return_value={"is_duplicate": False}), \
             patch("db.memories.save_memory", new_callable=AsyncMock, return_value=301) as mock_save:
            res = await mcp_server.add_memory(
                content="今晚她靠在我肩上说终于不焦虑了，我心里软得一塌糊涂。",
                importance=9,
                title="肩头的安心",
                is_protected=True,
            )
            self.assertEqual(res["status"], "created")
            self.assertTrue(res["memory"]["is_protected"])
            self.assertEqual(res["memory"]["authored_by"], "assistant")
            _, kwargs = mock_save.call_args
            self.assertTrue(kwargs["is_protected"])
            self.assertEqual(kwargs["authored_by"], "assistant")

    async def test_save_extracted_memory_refuses_auto_supersede_on_protected_memory(self):
        mock_conn = MagicMock()
        mock_tx = MagicMock()
        mock_tx.__aenter__ = AsyncMock(return_value=None)
        mock_tx.__aexit__ = AsyncMock(return_value=None)
        mock_conn.transaction = MagicMock(return_value=mock_tx)

        # INSERT 返回 400；predecessor #88 是 layer=1 但 is_protected=True，必须被保护！
        mock_conn.fetchrow = AsyncMock(side_effect=[
            {"id": 400},
            {"id": 88, "is_active": True, "superseded_by": None, "layer": 1, "is_pinned": False, "is_protected": True},
        ])
        mock_conn.execute = AsyncMock()
        mock_conn.fetch = AsyncMock(return_value=[])

        mock_pool = MagicMock()
        ctx = MagicMock()
        ctx.__aenter__ = AsyncMock(return_value=mock_conn)
        ctx.__aexit__ = AsyncMock(return_value=None)
        mock_pool.acquire = MagicMock(return_value=ctx)

        with patch.object(shared, "MEMORY_VECTOR_ENABLED", False), \
             patch("db.core.get_pool", new_callable=AsyncMock, return_value=mock_pool):
            res = await db_memories.save_extracted_memory(
                content="普通新碎片",
                importance=5,
                source_session="s1",
                supersede_id=88,
                candidate_ids=[88],
            )
            self.assertEqual(res["id"], 400)
            self.assertEqual(res["action"], "new")
            self.assertIsNone(res["superseded_id"])
            # 受保护记忆绝不被 execute UPDATE 归档
            mock_conn.execute.assert_not_called()

    def test_core_candidates_include_cross_day_recall_witness(self):
        events = [
            {
                "id": 12,
                "content": "常被想起的纪念事件",
                "importance": 6,
                "merged_from": [1],
                "recall_days_count": 4,
            }
        ]
        selected = memory_consolidator.select_core_candidates(events)
        self.assertEqual(len(selected), 1)
        self.assertIn("跨 4 个不同日期被召回印证", selected[0]["candidate_reasons"])

    async def test_fade_stale_fragments_dry_run_and_apply(self):
        mock_conn = MagicMock()
        mock_conn.fetch = AsyncMock(side_effect=[
            # dry_run fetch
            [{"id": 501, "content": "旧琐事1", "importance": 2, "created_at": None, "last_accessed": None}],
            # apply candidate fetch
            [{"id": 501, "content": "旧琐事1", "importance": 2, "created_at": None, "last_accessed": None}],
            # apply UPDATE RETURNING
            [{"id": 501}],
        ])
        mock_pool = MagicMock()
        ctx = MagicMock()
        ctx.__aenter__ = AsyncMock(return_value=mock_conn)
        ctx.__aexit__ = AsyncMock(return_value=None)
        mock_pool.acquire = MagicMock(return_value=ctx)

        with patch("db.core.get_pool", new_callable=AsyncMock, return_value=mock_pool):
            preview = await db_memories.fade_stale_fragments(stale_days=180, max_importance=4, dry_run=True)
            self.assertEqual(preview["status"], "preview")
            self.assertEqual(preview["matched_count"], 1)
            self.assertEqual(preview["faded_count"], 0)
            # 验证 SQL 严格排除 pinned 与 protected
            select_sql = mock_conn.fetch.call_args_list[0][0][0]
            self.assertIn("COALESCE(is_pinned, FALSE) = FALSE", select_sql)
            self.assertIn("COALESCE(is_protected, FALSE) = FALSE", select_sql)

            applied = await db_memories.fade_stale_fragments(stale_days=180, max_importance=4, dry_run=False)
            self.assertEqual(applied["status"], "ok")
            self.assertEqual(applied["faded_count"], 1)
            self.assertEqual(applied["faded_ids"], [501])


if __name__ == "__main__":
    unittest.main()
