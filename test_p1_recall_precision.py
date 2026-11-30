"""Comprehensive tests for P1 recall precision, temporal validity, fact_key, RRF, MMR, and recall_explain."""

import unittest
from datetime import date, datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import memory_extractor
import memory_pipeline
import shared
from db import memories as db_memories
from routes import dashboard as dashboard_routes


class TestChineseTimeIntentAndRrf(unittest.TestCase):
    def test_zero_dict_chinese_time_intent_parsing(self):
        today = date(2026, 11, 30)  # Monday

        res_yest = db_memories.parse_chinese_time_intent("昨天聊的那个电影叫什么", today=today)
        self.assertEqual(res_yest["start_date"], date(2026, 11, 29))
        self.assertEqual(res_yest["end_date"], date(2026, 11, 29))
        self.assertTrue(res_yest["is_historical"])

        res_last_week = db_memories.parse_chinese_time_intent("上周我们约了去哪儿来着", today=today)
        self.assertEqual(res_last_week["start_date"], date(2026, 11, 23))
        self.assertEqual(res_last_week["end_date"], date(2026, 11, 29))
        self.assertTrue(res_last_week["is_historical"])

        res_winter = db_memories.parse_chinese_time_intent("去年冬天一起去泡温泉", today=today)
        self.assertEqual(res_winter["start_date"], date(2025, 12, 1))
        self.assertEqual(res_winter["end_date"], date(2026, 2, 28))
        self.assertTrue(res_winter["is_historical"])

        res_exact = db_memories.parse_chinese_time_intent("2026年5月15日那天的事", today=today)
        self.assertEqual(res_exact["start_date"], date(2026, 5, 15))
        self.assertEqual(res_exact["end_date"], date(2026, 5, 15))

        res_hist = db_memories.parse_chinese_time_intent("我以前最喜欢喝什么咖啡", today=today)
        self.assertIsNone(res_hist["start_date"])
        self.assertTrue(res_hist["is_historical"])
        self.assertEqual(res_hist["label"], "历史回溯")

        res_plain = db_memories.parse_chinese_time_intent("晚上想吃火锅", today=today)
        self.assertIsNone(res_plain["start_date"])
        self.assertFalse(res_plain["is_historical"])
        self.assertEqual(res_plain["label"], "")

    def test_rrf_fusion_prefers_dual_channel_agreement(self):
        candidates = {
            1: {"kw_score": 0.9, "similarity": 0.88},  # both #1
            2: {"kw_score": 0.8, "similarity": 0.0},   # kw only #2
            3: {"kw_score": 0.0, "similarity": 0.85},  # sem only #2
        }
        scores = db_memories._compute_rrf_channel_scores(candidates, k=60)
        self.assertAlmostEqual(scores[1], 1.0, places=4)
        self.assertGreater(scores[1], scores[2])
        self.assertGreater(scores[1], scores[3])
        self.assertAlmostEqual(scores[2], scores[3], places=4)


class TestMmrDiversityDedup(unittest.TestCase):
    def test_mmr_filters_near_duplicate_and_keeps_distinct_candidates(self):
        candidates = [
            {"id": 1, "content": "阿狸昨天在咖啡店买了肉桂卷和热拿铁，觉得肉桂卷很香"},
            {"id": 2, "content": "阿狸昨天去咖啡店买了一个肉桂卷和热拿铁，觉得肉桂卷很香"},
            {"id": 3, "content": "周末计划去玄武湖划船看落日"},
        ]
        kept, filtered = db_memories.apply_mmr_diversity_dedup(candidates, threshold=0.72)
        self.assertEqual([c["id"] for c in kept], [1, 3])
        self.assertEqual(filtered, [2])


class TestFactKeyAndTemporalValidity(unittest.IsolatedAsyncioTestCase):
    def test_fact_key_strict_whitelist(self):
        for key in shared.ALLOWED_FACT_KEYS:
            self.assertEqual(shared.normalize_fact_key(key.upper()), key)
        self.assertIsNone(shared.normalize_fact_key("state:invented_key"))
        self.assertIsNone(shared.normalize_fact_key("custom:hobby"))
        self.assertIsNone(shared.normalize_fact_key(""))
        self.assertIsNone(shared.normalize_fact_key(None))

    def test_validity_factor_present_vs_historical_vs_window(self):
        today = date(2026, 11, 30)
        present_intent = db_memories.parse_chinese_time_intent("现在喝什么", today=today)
        hist_intent = db_memories.parse_chinese_time_intent("以前喝什么", today=today)
        win_intent = db_memories.parse_chinese_time_intent("2026年8月15日喝什么", today=today)

        # 已过期的旧习惯（截至 2026-10-01）
        f_pres, s_pres = db_memories._compute_validity_factor(date(2026, 1, 1), date(2026, 10, 1), today, present_intent)
        self.assertEqual(s_pres, "expired")
        self.assertLess(f_pres, 0.5)

        f_hist, s_hist = db_memories._compute_validity_factor(date(2026, 1, 1), date(2026, 10, 1), today, hist_intent)
        self.assertEqual(s_hist, "historical_ok")
        self.assertEqual(f_hist, 1.0)

        f_win, s_win = db_memories._compute_validity_factor(date(2026, 1, 1), date(2026, 10, 1), today, win_intent)
        self.assertEqual(s_win, "window_match")
        self.assertGreater(f_win, 1.0)

        # 未生效的未来事实
        f_fut, s_fut = db_memories._compute_validity_factor(date(2026, 12, 15), None, today, present_intent)
        self.assertEqual(s_fut, "future")
        self.assertLess(f_fut, 1.0)

    def test_memory_date_prefix_annotates_expired_and_future(self):
        expired_prefix = memory_pipeline._memory_date_prefix({
            "event_date": date(2026, 5, 1),
            "valid_until": date(2026, 10, 1),
            "validity_status": "expired",
        })
        self.assertIn("[历史·截至 2026-10-01]", expired_prefix)

        future_prefix = memory_pipeline._memory_date_prefix({
            "event_date": date(2026, 12, 1),
            "valid_as_of": date(2026, 12, 1),
            "validity_status": "future",
        })
        self.assertIn("[2026-12-01 起]", future_prefix)

    async def test_save_extracted_memory_retires_legacy_and_same_fact_key(self):
        mock_conn = MagicMock()
        mock_tx = MagicMock()
        mock_tx.__aenter__ = AsyncMock(return_value=None)
        mock_tx.__aexit__ = AsyncMock(return_value=None)
        mock_conn.transaction = MagicMock(return_value=mock_tx)

        # 第一次 fetchrow: INSERT RETURNING id=200; 第二次 fetchrow: legacy predecessor id=50
        mock_conn.fetchrow = AsyncMock(side_effect=[
            {"id": 200},
            {"id": 50, "is_active": True, "superseded_by": None, "layer": 1, "is_pinned": False},
        ])
        mock_conn.execute = AsyncMock(return_value="UPDATE 1")
        # 同 fact_key 自动关闭更早一条普通碎片 id=88
        mock_conn.fetch = AsyncMock(return_value=[{"id": 88}])

        mock_pool = MagicMock()
        pool_ctx = MagicMock()
        pool_ctx.__aenter__ = AsyncMock(return_value=mock_conn)
        pool_ctx.__aexit__ = AsyncMock(return_value=None)
        mock_pool.acquire = MagicMock(return_value=pool_ctx)

        with patch.object(shared, "MEMORY_VECTOR_ENABLED", False), \
             patch("db.core.get_pool", new_callable=AsyncMock, return_value=mock_pool):
            res = await db_memories.save_extracted_memory(
                content="阿狸现在改喝热拿铁了",
                importance=7,
                source_session="s1",
                supersede_id=50,
                candidate_ids=[50],
                fact_key="pref:drink",
                valid_as_of="2026-11-30",
            )
            self.assertEqual(res["id"], 200)
            self.assertEqual(res["action"], "supersede")
            self.assertEqual(res["superseded_id"], 50)
            self.assertEqual(res["retired_fact_key_ids"], [88])
            self.assertEqual(res["fact_key"], "pref:drink")
            # 验证对旧记忆 50 补写了 valid_until 与 fact_key
            exec_sql, *exec_args = mock_conn.execute.call_args[0]
            self.assertIn("valid_until = COALESCE(valid_until", exec_sql)
            self.assertEqual(exec_args[0], 50)
            self.assertEqual(exec_args[3], "pref:drink")


class TestSoftSeenAndRecallExplain(unittest.IsolatedAsyncioTestCase):
    async def test_soft_seen_sinks_recent_memory_but_keeps_sole_match(self):
        mock_conn = MagicMock()
        now_utc = datetime(2026, 11, 30, 5, 0, tzinfo=timezone.utc)
        mock_conn.fetch = AsyncMock(return_value=[
            {
                "id": 10,
                "content": "阿狸昨天去玄武湖散步了",
                "importance": 8,
                "created_at": now_utc,
                "event_date": date(2026, 11, 29),
                "is_pinned": False,
                "fact_key": None,
                "valid_as_of": None,
                "valid_until": None,
                "is_active": True,
                "hit_count": 2,
                "effective_days": 1.0,
                "score": 0.90,
            },
            {
                "id": 20,
                "content": "阿狸喜欢玄武湖旁边的桂花树",
                "importance": 7,
                "created_at": now_utc,
                "event_date": date(2026, 11, 20),
                "is_pinned": False,
                "fact_key": None,
                "valid_as_of": None,
                "valid_until": None,
                "is_active": True,
                "hit_count": 1,
                "effective_days": 10.0,
                "score": 0.50,
            },
        ])
        mock_conn.execute = AsyncMock()
        mock_pool = MagicMock()
        pool_ctx = MagicMock()
        pool_ctx.__aenter__ = AsyncMock(return_value=mock_conn)
        pool_ctx.__aexit__ = AsyncMock(return_value=None)
        mock_pool.acquire = MagicMock(return_value=pool_ctx)

        with patch.object(shared, "MEMORY_VECTOR_ENABLED", False), \
             patch.object(shared, "MEMORY_SOFT_SEEN_DECAY", 0.15), \
             patch.object(shared, "MIN_SCORE_THRESHOLD", 0.15), \
             patch("db.core.get_pool", new_callable=AsyncMock, return_value=mock_pool):
            out = await db_memories.search_memories(
                "玄武湖散步",
                limit=5,
                soft_seen_ids=[10],
                include_mode=True,
                include_diag=True,
            )
            results = out["results"]
            # id=10 虽原始分 0.90 更高，但因在 soft_seen 中被乘 0.15 -> 0.135 沉到 id=20 (0.50) 后面；
            # 且因为原始分 0.90 >= 0.15 地板分，仍留在结果里不被拉黑！
            self.assertEqual([r["id"] for r in results], [20, 10])
            self.assertEqual(out["diag"]["soft_seen_downweighted"], [10])

    async def test_recall_explain_visible_log_and_bounded_ring_buffer(self):
        memory_pipeline._RECALL_EXPLAIN_LOG.clear()
        for i in range(65):
            memory_pipeline.record_recall_explain(
                {
                    "req_id": f"r{i:02d}",
                    "gate": "放行",
                    "time_window": "2026-11-23~11-29",
                    "fusion": "rrf",
                    "raw_candidates": 12,
                    "soft_seen_downweighted": [1],
                    "expired_downweighted": [2],
                    "mmr_filtered": [3],
                    "rerank_in": 9,
                    "injected_memory_ids": [10, 20],
                    "memory_chars": 320,
                    "conversation_fragments": 1,
                    "conversation_chars": 180,
                    "budget_chars": 1200,
                },
                emit_log=False,
            )
        # 严格限制最多 50 条，防 512MB 内存增长
        self.assertEqual(len(memory_pipeline._RECALL_EXPLAIN_LOG), 50)
        recent = memory_pipeline.get_recent_recall_explains(limit=5)
        self.assertEqual(recent[0]["req_id"], "r64")

        line = memory_pipeline.format_recall_explain_log_line(recent[0])
        self.assertIn("🧭 req=r64 召回诊断: 门控=放行", line)
        self.assertIn("时间窗=2026-11-23~11-29", line)
        self.assertIn("融合=RRF", line)
        self.assertIn("软降权1", line)
        self.assertIn("过期降权1", line)
        self.assertIn("MMR滤1", line)
        self.assertIn("重排留2/9", line)
        self.assertIn("合计500/1200字", line)

        skip_line = memory_pipeline.format_recall_explain_log_line(
            {"req_id": "s01", "gate": "跳过(轻消息)", "due_count": 1}
        )
        self.assertEqual(skip_line, "🧭 req=s01 召回诊断: 门控=跳过(轻消息) | 提醒=1条 | 记忆=0 | 对话=0")

        api_res = await dashboard_routes.api_get_recall_explain(limit=3)
        self.assertEqual(api_res["status"], "ok")
        self.assertEqual(api_res["count"], 3)
        self.assertEqual(api_res["entries"][0]["req_id"], "r64")


if __name__ == "__main__":
    unittest.main()
