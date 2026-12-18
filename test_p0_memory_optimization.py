"""Tests for P0 memory & attention optimization + upstream Pawwake 4.2.1 excerpts."""

import asyncio
import unittest
from datetime import datetime, timezone
from unittest.mock import AsyncMock, patch

import mcp_server
import memory_pipeline
import partition_engine
import recall_rerank
import shared
from db import search as db_search


class TestUpstream421MatchCenteredExcerpts(unittest.TestCase):
    def test_memory_snippet_centers_on_matched_sentences(self):
        prefix = "第一句是无关的背景介绍，用来拉长整条记忆的前缀内容。" * 8
        target = "最关键的是她对芒果和海鲜严重过敏，千万别点芒果班戟。"
        suffix = "最后一段又是日常寒暄和其他零碎补充内容，长度也足够长。" * 8
        content = prefix + target + suffix
        self.assertGreater(len(content), 350)

        snippet = memory_pipeline._memory_snippet(content, ["芒果", "过敏"], max_chars=300)
        self.assertLessEqual(len(snippet), 301)  # 300 chars + optional ellipsis
        self.assertIn("芒果", snippet)
        self.assertIn("过敏", snippet)
        self.assertTrue(snippet.endswith("…"))

    def test_memory_snippet_short_content_unmodified(self):
        short = "阿狸喜欢喝热乌龙茶。"
        self.assertEqual(memory_pipeline._memory_snippet(short, ["乌龙茶"]), short)

    def test_conversation_content_excerpt_centers_around_match(self):
        prefix = "甲" * 180
        keyword = "蘸水菜配方"
        suffix = "乙" * 180
        content = prefix + keyword + suffix

        excerpt = db_search._content_excerpt(content, 200, terms=[keyword])
        self.assertIn(keyword, excerpt)
        self.assertTrue(excerpt.startswith("…（省略）"))
        self.assertTrue(excerpt.endswith("…（省略）"))

    def test_conversation_content_excerpt_semantic_fallback_truncates_head(self):
        content = "头部核心内容" + ("丙" * 250)
        excerpt = db_search._content_excerpt(content, 200, terms=[])
        self.assertTrue(excerpt.startswith("头部核心内容"))
        self.assertTrue(excerpt.endswith("…（省略）"))


class TestTrivialMessageGate(unittest.IsolatedAsyncioTestCase):
    def test_trivial_messages_are_detected(self):
        trivial_samples = [
            "",
            "   ",
            "???",
            "。。。",
            "😂😂😂",
            "嗯",
            "嗯嗯嗯",
            "哦哦",
            "好的",
            "好哒~",
            "好呀！",
            "收到",
            "知道了",
            "哈哈哈哈",
            "早安",
            "晚安呀",
            "宝宝晚安",
            "老公抱抱",
            "抱抱！",
            "贴贴嘛",
            "ok",
            "OK!!",
            "haha",
            "thanks",
            "2026-11-30 10:00 嗯嗯 (Mon 26-11-30 10:00:00)",
        ]
        for sample in trivial_samples:
            with self.subTest(sample=sample):
                self.assertTrue(memory_pipeline.is_trivial_message(sample))

    def test_short_substantive_messages_are_never_blocked(self):
        substantive_samples = [
            "头疼",
            "鼻子又麻了",
            "冷",
            "困",
            "累",
            "饿了",
            "胃痛",
            "发烧",
            "好冷",
            "好累",
            "宝宝头疼",
            "过敏了",
            "吃药",
            "下雨了",
            "在干嘛",
            "吃什么",
            "晚安，明天记得叫我吃药",
            "12月1日",
            "嗯，我明天去医院",
            "想你",
            "爱你",
        ]
        for sample in substantive_samples:
            with self.subTest(sample=sample):
                self.assertFalse(memory_pipeline.is_trivial_message(sample))

    async def test_trivial_gate_skips_search_but_preserves_due_reminders(self):
        due_rows = [
            {
                "id": 99,
                "content": "提醒阿狸晚上九点吃药",
                "remind_at": datetime(2026, 11, 30, 13, 0, tzinfo=timezone.utc),
                "reminder_claimed_at": datetime(2026, 11, 30, 13, 1, tzinfo=timezone.utc),
            }
        ]
        claims = []
        with patch.object(shared, "MEMORY_ENABLED", True), \
             patch.object(shared, "MAX_MEMORIES_INJECT", 5), \
             patch.object(shared, "TRIVIAL_MESSAGE_GATE_ENABLED", True), \
             patch("memory_pipeline._claim_due_reminders", new_callable=AsyncMock, return_value=due_rows), \
             patch("memory_pipeline._search_memories_for_injection", new_callable=AsyncMock) as mock_search:
            text = await memory_pipeline.build_memory_text(
                "嗯嗯",
                session_id="s1",
                pending_reminder_claims=claims,
                include_pinned=False,
                preloaded_pinned_ids={1},
            )
            mock_search.assert_not_called()
            self.assertIn("【到期的提醒】", text)
            self.assertNotIn("<due_reminders>", text)
            self.assertIn("提醒阿狸晚上九点吃药", text)
            self.assertNotIn("【常驻共同记忆】", text)
            self.assertNotIn("【回想起来的往事】", text)
            self.assertEqual(len(claims), 1)

    async def test_trivial_gate_skips_conversation_recall(self):
        with patch.object(shared, "CONVERSATION_RECALL_ENABLED", True), \
             patch.object(shared, "MAX_CONVERSATIONS_INJECT", 3), \
             patch.object(shared, "TRIVIAL_MESSAGE_GATE_ENABLED", True), \
             patch("memory_pipeline._search_conversations_for_injection", new_callable=AsyncMock) as mock_conv:
            text, fids, mids = await memory_pipeline.build_conversation_recall_text("抱抱", "s1", [])
            mock_conv.assert_not_called()
            self.assertEqual(text, "")
            self.assertEqual(fids, [])
            self.assertEqual(mids, [])


class TestPinnedPrefixAndDynamicBudget(unittest.IsolatedAsyncioTestCase):
    async def test_partition_prefix_includes_pinned_once_and_tail_omits_pinned(self):
        pinned_rows = [
            {"id": 1, "content": "核心锚点：阿狸海鲜过敏", "created_at": "2026-11-01 00:00:00"},
        ]
        with patch.object(shared, "MEMORY_ENABLED", True), \
             patch.object(shared, "MAX_MEMORIES_INJECT", 5), \
             patch.object(shared, "TRIVIAL_MESSAGE_GATE_ENABLED", True), \
             patch.object(shared, "DYNAMIC_INJECTION_BUDGET_CHARS", 1200), \
             patch("memory_pipeline._get_pinned_memories_or_empty", new_callable=AsyncMock, return_value=pinned_rows), \
             patch("memory_pipeline._claim_due_reminders", new_callable=AsyncMock, return_value=[]), \
             patch("db.conversations.get_active_seen_memory_ids", new_callable=AsyncMock, return_value=[]), \
             patch("memory_pipeline._search_memories_for_injection", new_callable=AsyncMock) as mock_search:
            mock_search.return_value = [
                {"id": 1, "content": "核心锚点：阿狸海鲜过敏", "created_at": "2026-11-01 00:00:00"},
                {"id": 7, "content": "上周去了玄武湖散步", "created_at": "2026-11-25 00:00:00"},
            ]
            pinned_text, pinned_ids = await memory_pipeline.build_pinned_memories_prefix_text()
            self.assertEqual(pinned_ids, {1})
            self.assertIn("【常驻共同记忆】", pinned_text)
            self.assertNotIn("<pinned_memories>", pinned_text)

            prefix_prompt = partition_engine.assemble_partition_system_prompt(
                "基础人设",
                client_system_text="客户端工具说明",
                pinned_prefix_text=pinned_text,
            )
            self.assertEqual(prefix_prompt.count("【常驻共同记忆】"), 1)
            self.assertIn("核心锚点：阿狸海鲜过敏", prefix_prompt)

            # 动态末尾强制 include_pinned=False，严防首尾重复注入
            tail_text = await memory_pipeline.build_memory_text(
                "周末想去湖边走走",
                session_id="s1",
                include_pinned=False,
                preloaded_pinned_ids=pinned_ids,
            )
            self.assertNotIn("【常驻共同记忆】", tail_text)
            self.assertNotIn("核心锚点：阿狸海鲜过敏", tail_text)
            self.assertIn("【回想起来的往事】", tail_text)
            self.assertNotIn("<retrieved_memories>", tail_text)
            self.assertNotIn("权威事实", tail_text)
            self.assertIn("上周去了玄武湖散步", tail_text)
            # 确认 pinned_ids 被透传到 exclude_ids
            _, _, passed_exclude_ids, _ = mock_search.call_args[0]
            self.assertIn(1, passed_exclude_ids)

    async def test_dynamic_memory_budget_trims_excess_and_syncs_injected_ids(self):
        long_memories = [
            {"id": 11, "content": "甲" * 260, "created_at": "2026-11-20 00:00:00"},
            {"id": 12, "content": "乙" * 260, "created_at": "2026-11-21 00:00:00"},
            {"id": 13, "content": "丙" * 260, "created_at": "2026-11-22 00:00:00"},
        ]
        injected_ids = []
        with patch.object(shared, "MEMORY_ENABLED", True), \
             patch.object(shared, "MAX_MEMORIES_INJECT", 5), \
             patch.object(shared, "TRIVIAL_MESSAGE_GATE_ENABLED", True), \
             patch("memory_pipeline._claim_due_reminders", new_callable=AsyncMock, return_value=[]), \
             patch("db.conversations.get_active_seen_memory_ids", new_callable=AsyncMock, return_value=[]), \
             patch("memory_pipeline._search_memories_for_injection", new_callable=AsyncMock, return_value=long_memories):
            text = await memory_pipeline.build_memory_text(
                "查一下最近计划",
                session_id="s1",
                injected_ids=injected_ids,
                include_pinned=False,
                preloaded_pinned_ids=set(),
                max_retrieved_chars=560,
            )
            self.assertIn("甲" * 20, text)
            self.assertIn("乙" * 20, text)
            self.assertNotIn("丙" * 20, text)
            self.assertEqual(injected_ids, [11, 12])

    async def test_conversation_recall_budget_trims_fragments_and_syncs_ids(self):
        candidates = [
            {"session_id": "old1", "fragment_id": "f1", "message_ids": [101, 102], "date": "2026-11-01", "text": "A" * 240},
            {"session_id": "old2", "fragment_id": "f2", "message_ids": [201, 202], "date": "2026-11-02", "text": "B" * 240},
            {"session_id": "old3", "fragment_id": "f3", "message_ids": [301, 302], "date": "2026-11-03", "text": "C" * 240},
        ]
        with patch.object(shared, "CONVERSATION_RECALL_ENABLED", True), \
             patch.object(shared, "MAX_CONVERSATIONS_INJECT", 3), \
             patch.object(shared, "TRIVIAL_MESSAGE_GATE_ENABLED", True), \
             patch("db.conversations.get_session_cache_state", new_callable=AsyncMock, return_value={"a_start_round": 0, "seen_fragment_ids": []}), \
             patch("memory_pipeline._search_conversations_for_injection", new_callable=AsyncMock, return_value=candidates):
            text, fids, mids = await memory_pipeline.build_conversation_recall_text(
                "上次聊过的旅行细节", "cur", [], max_chars=500
            )
            self.assertIn("【回想起来的对话】", text)
            self.assertNotIn("<retrieved_conversations>", text)
            self.assertNotIn("非阿狸本次发言", text)
            self.assertEqual(fids, ["f1", "f2"])
            self.assertEqual(mids, [101, 102, 201, 202])
            self.assertNotIn("C" * 20, text)

    async def test_rerank_receives_same_excerpt_as_injection(self):
        long_content = ("前缀废话。" * 40) + "她最爱喝桂花乌龙茶。" + ("后缀废话。" * 40)
        captured_for_rerank = []

        async def fake_rerank(model, query, candidates, kind):
            captured_for_rerank.extend(candidates)
            return candidates

        with patch.object(shared, "MEMORY_RERANK_ENABLED", True), \
             patch.object(shared, "RERANK_MODEL", "Qwen/Qwen3-Reranker-8B"), \
             patch("db.memories.search_memories", new_callable=AsyncMock, return_value={
                 "results": [{"id": 5, "content": long_content, "importance": 8}],
                 "mode": "hybrid",
                 "keywords": ["桂花", "乌龙茶"],
             }), \
             patch.object(recall_rerank, "rerank", side_effect=fake_rerank):
            picked = await memory_pipeline._search_memories_for_injection("桂花乌龙茶", limit=3)
            self.assertEqual(len(picked), 1)
            self.assertEqual(len(captured_for_rerank), 1)
            self.assertEqual(picked[0]["content"], captured_for_rerank[0]["content"])
            self.assertIn("桂花乌龙茶", picked[0]["content"])
            self.assertLessEqual(len(picked[0]["content"]), 301)


class TestMcpCatalogAndGetMemory(unittest.IsolatedAsyncioTestCase):
    async def test_search_memories_default_full_and_optional_catalog(self):
        long_body = "这是一条超过五十个字符的完整记忆内容，用来验证默认模式返回全文而目录模式只返回极短预览。"
        sample_rows = [
            {
                "id": 42,
                "content": long_body,
                "importance": 8,
                "title": "乌龙茶偏好",
                "layer": 2,
                "event_date": "2026-11-20",
                "is_pinned": False,
                "is_active": True,
                "score": 0.91234,
            }
        ]
        with patch.object(shared, "DATABASE_ENABLED", True), \
             patch.object(shared, "MEMORY_ENABLED", True), \
             patch("db.memories.search_memories", new_callable=AsyncMock, return_value={"results": sample_rows, "mode": "hybrid"}):
            # 默认 catalog=False 返回完整正文
            full_res = await mcp_server.search_memories("乌龙茶")
            self.assertFalse(full_res["catalog"])
            self.assertEqual(full_res["memories"][0]["content"], long_body)

            # catalog=True 返回紧凑目录，不含整段 content
            cat_res = await mcp_server.search_memories("乌龙茶", catalog=True)
            self.assertTrue(cat_res["catalog"])
            item = cat_res["memories"][0]
            self.assertEqual(item["id"], 42)
            self.assertEqual(item["title"], "乌龙茶偏好")
            self.assertNotIn("content", item)
            self.assertLessEqual(len(item["preview"]), mcp_server._CATALOG_PREVIEW_CHARS + 1)

    async def test_list_recent_memories_catalog_mode(self):
        rows = [
            {
                "id": 8,
                "content": "阿狸昨天在咖啡店写了一下午代码并买了肉桂卷" * 3,
                "importance": 6,
                "title": "咖啡店写代码",
                "layer": 1,
                "created_at": datetime(2026, 11, 29, 8, 0, tzinfo=timezone.utc),
                "is_pinned": False,
                "is_active": True,
            }
        ]
        with patch.object(shared, "DATABASE_ENABLED", True), \
             patch.object(shared, "MEMORY_ENABLED", True), \
             patch("db.memories.get_recent_memories", new_callable=AsyncMock, return_value=rows):
            cat_res = await mcp_server.list_recent_memories(limit=5, catalog=True)
            self.assertTrue(cat_res["catalog"])
            self.assertEqual(cat_res["memories"][0]["id"], 8)
            self.assertEqual(cat_res["memories"][0]["date"], "2026-11-29")
            self.assertNotIn("content", cat_res["memories"][0])

    async def test_get_memory_single_and_batch(self):
        row_10 = {"id": 10, "content": "全文10", "importance": 7, "title": "T10", "layer": 1, "is_active": True, "is_pinned": False}
        row_20 = {"id": 20, "content": "全文20", "importance": 9, "title": "T20", "layer": 2, "is_active": True, "is_pinned": True}

        async def fake_by_ids(ids):
            mapping = {10: row_10, 20: row_20}
            return [mapping[i] for i in ids if i in mapping]

        with patch.object(shared, "DATABASE_ENABLED", True), \
             patch.object(shared, "MEMORY_ENABLED", True), \
             patch("db.memories.get_memories_by_ids", side_effect=fake_by_ids):
            single = await mcp_server.get_memory(memory_id=10)
            self.assertEqual(single["status"], "ok")
            self.assertEqual(single["memory"]["content"], "全文10")

            batch = await mcp_server.get_memory(memory_ids=[20, 999, 10])
            self.assertEqual(batch["count"], 2)
            self.assertEqual([m["id"] for m in batch["memories"]], [20, 10])
            self.assertEqual(batch["missing_ids"], [999])

            with self.assertRaises(ValueError):
                await mcp_server.get_memory(memory_id=999)

            with self.assertRaises(ValueError):
                await mcp_server.get_memory()

    async def test_recall_conversation_snippets_defaults_to_full_content(self):
        long_ctx = "前情铺垫" * 40  # 160 chars (> 80)
        long_hit = "关键原话" * 80  # 320 chars (> 200)
        messages = {
            0: {"id": 1, "role": "user", "content": long_ctx, "created_at": "2026-11-28T10:00:00+00:00"},
            1: {"id": 2, "role": "assistant", "content": long_hit, "created_at": "2026-11-28T10:01:00+00:00"},
        }
        compact_frags, _ = db_search._assemble_fragments(messages, [0, 1], {1}, ("关键原话",), full_content=False)
        self.assertIn("…（省略）", compact_frags[0][0]["content"])
        self.assertIn("…（省略）", compact_frags[0][1]["content"])

        full_frags, _ = db_search._assemble_fragments(messages, [0, 1], {1}, ("关键原话",), full_content=True)
        self.assertEqual(full_frags[0][0]["content"], long_ctx)
        self.assertEqual(full_frags[0][1]["content"], long_hit)

        # 极端超长消息（>2000字）触发安全护栏，按关键词居中保护截断
        giant_paste = ("前缀填充" * 400) + "核心暗号在此" + ("后缀填充" * 400)
        giant_frags, _ = db_search._assemble_fragments(
            {0: {"id": 3, "role": "user", "content": giant_paste, "created_at": "2026-11-28T10:02:00+00:00"}},
            [0],
            {0},
            ("核心暗号在此",),
            full_content=True,
        )
        capped = giant_frags[0][0]["content"]
        self.assertIn("核心暗号在此", capped)
        self.assertIn("…（省略）", capped)
        self.assertLessEqual(len(capped), db_search._FULL_CONTENT_MAX_CHARS + 20)

        with patch.object(shared, "DATABASE_ENABLED", True), \
             patch.object(shared, "CONVERSATION_RECALL_ENABLED", True), \
             patch("db.search.search_chat_fragments", new_callable=AsyncMock, return_value=([{"session_id": "s1", "fragments": full_frags}], 1)) as mock_frag:
            res = await mcp_server.recall_conversation_snippets("关键原话")
            self.assertTrue(res["full_content"])
            self.assertTrue(mock_frag.call_args.kwargs["full_content"])
            self.assertEqual(res["snippets"][0]["snippet"][1]["content"], long_hit)

            await mcp_server.recall_conversation_snippets("关键原话", full_content=False)
            self.assertFalse(mock_frag.call_args.kwargs["full_content"])


class TestConcurrencyGuardrails(unittest.IsolatedAsyncioTestCase):
    async def test_concurrent_partition_rotation_executes_summary_only_once(self):
        # 构造 5 轮历史，X=2，a_start_round=0 → A区2轮，B区3轮 >= X=2，触发轮转
        all_msgs = []
        for i in range(5):
            all_msgs.append({"role": "user", "content": f"u{i}"})
            all_msgs.append({"role": "assistant", "content": f"a{i}"})
        all_msgs.append({"role": "user", "content": "当前新消息"})

        db_state = {"summary_parts": [], "a_start_round": 0}
        summary_calls = 0

        async def fake_get_state(sid):
            return {"summary_parts": list(db_state["summary_parts"]), "a_start_round": db_state["a_start_round"]}

        async def fake_save_state(sid, parts, a_start):
            db_state["summary_parts"] = list(parts)
            db_state["a_start_round"] = a_start

        async def fake_generate_summary(msgs, sid):
            nonlocal summary_calls
            summary_calls += 1
            await asyncio.sleep(0.05)
            return f"摘要#{summary_calls}"

        with patch.object(shared, "CACHE_PARTITION_X", 2), \
             patch.object(shared, "CACHE_PARTITION_TRIGGER", "rounds"), \
             patch.object(shared, "CACHE_SUMMARY_MODEL", "mock-summary-model"), \
             patch.object(shared, "MEMORY_ENABLED", False), \
             patch("db.conversations.get_session_cache_state", side_effect=fake_get_state), \
             patch("db.conversations.save_session_cache_state", side_effect=fake_save_state), \
             patch("partition_engine.generate_summary", side_effect=fake_generate_summary), \
             patch("partition_engine.fold_summary_parts", new_callable=AsyncMock, side_effect=lambda parts, protected_tail=1: parts):
            res1, res2 = await asyncio.gather(
                partition_engine.build_partitioned_messages("sess-race", list(all_msgs), "人设", "当前新消息"),
                partition_engine.build_partitioned_messages("sess-race", list(all_msgs), "人设", "当前新消息"),
            )
            # 两个并发请求命中同一轮转点时，摘要模型只会被调用一次
            self.assertEqual(summary_calls, 1)
            self.assertEqual(db_state["a_start_round"], 2)
            self.assertEqual(db_state["summary_parts"], ["摘要#1"])
            self.assertEqual(len(res1), len(res2))

    async def test_background_task_semaphore_caps_concurrency(self):
        active = 0
        peak = 0

        async def worker():
            nonlocal active, peak
            async with shared.get_background_task_semaphore():
                active += 1
                peak = max(peak, active)
                await asyncio.sleep(0.03)
                active -= 1

        with patch.object(shared, "BACKGROUND_TASK_MAX_CONCURRENCY", 2):
            await asyncio.gather(*(worker() for _ in range(6)))

        self.assertEqual(peak, 2)


class TestFirstPersonPromptRefinements(unittest.TestCase):
    def test_pinned_memories_placed_before_client_ui_and_uses_first_person_header(self):
        pinned_block = memory_pipeline.format_pinned_memories_block([
            {"id": 1, "content": "海鲜过敏不能吃虾蟹", "created_at": "2026-11-01 00:00:00"},
        ])
        self.assertIn("以下是我与阿狸设为常驻的共同记忆，供持续保持一致：", pinned_block)

        with patch.object(shared, "MEMORY_ENABLED", True), \
             patch.object(shared, "DATABASE_ENABLED", True):
            assembled = partition_engine.assemble_partition_system_prompt(
                "<Soul_Core_Directives>核心人设</Soul_Core_Directives>",
                client_system_text="【互动界面能力】长篇客户端组件规范...",
                pinned_prefix_text=pinned_block,
            )

        soul_pos = assembled.index("<Soul_Core_Directives>")
        guide_pos = assembled.index("# 记忆应用")
        pinned_pos = assembled.index("【常驻共同记忆】")
        ui_pos = assembled.index("【互动界面能力】")
        self.assertLess(soul_pos, guide_pos)
        self.assertLess(guide_pos, pinned_pos)
        self.assertLess(pinned_pos, ui_pos)
        self.assertIn("【回想起来的往事】与【回想起来的对话】", assembled)
        self.assertNotIn("<retrieved_memories>", assembled)
        self.assertNotIn("<retrieved_conversations>", assembled)
        self.assertNotIn("注入", assembled)

    def test_conversation_candidates_maps_first_person_roles_and_strips_tool_json_noise(self):
        results = [
            {
                "session_id": "s_old",
                "fragments": [
                    [
                        {"role": "user", "content": "帮我查下上次的记忆", "created_at": "2026-11-28T10:00:00+00:00"},
                        {"role": "assistant", "content": "   ", "created_at": "2026-11-28T10:00:05+00:00"},
                        {"role": "tool", "content": '{"status":"ok","memories":[{"id":1,"content":"raw json"}]}', "created_at": "2026-11-28T10:00:06+00:00"},
                        {"role": "assistant", "content": "查到了，那天我们去看了银杏。", "created_at": "2026-11-28T10:00:10+00:00"},
                    ],
                    [
                        {"role": "tool", "content": '{"only_tool":true}', "created_at": "2026-11-28T10:01:00+00:00"},
                    ],
                ],
                "fragment_ids": ["f_mix", "f_tool_only"],
                "fragment_message_ids": [[11, 12, 13, 14], [21]],
            }
        ]
        candidates = memory_pipeline._conversation_candidates(results, limit=5)
        self.assertEqual(len(candidates), 1)
        cand = candidates[0]
        self.assertEqual(cand["fragment_id"], "f_mix")
        self.assertEqual(cand["message_ids"], [11, 14])
        self.assertIn("阿狸: 帮我查下上次的记忆", cand["text"])
        self.assertIn("我: 查到了，那天我们去看了银杏。", cand["text"])
        self.assertNotIn("用户:", cand["text"])
        self.assertNotIn("AI:", cand["text"])
        self.assertNotIn("工具:", cand["text"])
        self.assertNotIn("raw json", cand["text"])

    def test_gateway_context_uses_first_person_present_time_without_qa_boilerplate(self):
        inj = partition_engine.build_time_injection()
        self.assertTrue(inj.startswith("[此刻时间："))
        self.assertTrue(inj.endswith("]"))
        self.assertNotIn("<gateway_context>", inj)
        self.assertNotIn("非阿狸发言", inj)
        self.assertNotIn("物理环境背景", inj)
        self.assertNotIn("回答涉及", inj)
        self.assertNotIn("现实客观时间", inj)

        # 暗牌灵感已改为锚定在抽牌时的历史用户消息上，此处不再挂载
        inj_with_hint = partition_engine.build_time_injection(secret_hand_hint="ignored")
        self.assertEqual(inj_with_hint, inj)

        # 仅时间眉批时直接空一行；附带回忆块时用 --- 与阿狸正文分隔
        time_only_msg = partition_engine._assemble_current_user_message([inj], "晚安呀")
        self.assertEqual(time_only_msg["content"], f"{inj}\n\n晚安呀")
        with_mem_msg = partition_engine._assemble_current_user_message(
            [inj, "【回想起来的往事】\n- 阿狸喜欢桂花乌龙茶"],
            "晚安呀",
        )
        self.assertEqual(
            with_mem_msg["content"],
            f"{inj}\n\n【回想起来的往事】\n- 阿狸喜欢桂花乌龙茶\n\n---\n\n晚安呀",
        )

        # 摘要引导语去命令化校验
        self.assertTrue(partition_engine.SUMMARY_CONTEXT_HEADER.startswith("[前情回顾："))
        self.assertNotIn("gateway_context", partition_engine.SUMMARY_CONTEXT_HEADER)
        self.assertNotIn("不得", partition_engine.SUMMARY_CONTEXT_HEADER)


if __name__ == "__main__":
    unittest.main()
