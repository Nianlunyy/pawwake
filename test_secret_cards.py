import asyncio
import base64
import json
import random
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, patch

import db.secret_cards as db_secret_cards
import heartbeat_service
import mcp_server
import partition_engine
import routes.chat as chat_routes
import routes.secret_cards as secret_routes
import shared


class FakePoolAndConn:
    """内存态轻量 asyncpg 连接模拟，完整覆盖 SQL 读写与事务分支。"""

    def __init__(self):
        self.cards: list[dict] = []
        self.next_id = 1
        self.deck_state = {
            "id": 1,
            "current_round": 0,
            "active_hand": None,
            "updated_at": datetime.now(timezone.utc),
        }

    def acquire(self):
        return _ConnCtx(self)


class _TxCtx:
    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False


class _ConnCtx:
    def __init__(self, store: FakePoolAndConn):
        self.store = store

    async def __aenter__(self):
        return _FakeConn(self.store)

    async def __aexit__(self, exc_type, exc, tb):
        return False


class _FakeConn:
    def __init__(self, store: FakePoolAndConn):
        self.store = store

    def transaction(self):
        return _TxCtx()

    async def execute(self, sql: str, *args):
        norm = " ".join(sql.split())
        if norm.startswith("INSERT INTO secret_deck_state"):
            return "INSERT 0 1"
        if norm.startswith("DELETE FROM secret_cards WHERE id = $1"):
            cid = int(args[0])
            before = len(self.store.cards)
            self.store.cards = [c for c in self.store.cards if c["id"] != cid]
            return f"DELETE {before - len(self.store.cards)}"
        if norm.startswith("UPDATE secret_cards SET last_drawn_round = $1 WHERE id = ANY($2"):
            rnd = int(args[0])
            ids = set(int(i) for i in args[1])
            for c in self.store.cards:
                if c["id"] in ids:
                    c["last_drawn_round"] = rnd
            return f"UPDATE {len(ids)}"
        if norm.startswith("UPDATE secret_deck_state SET current_round = $1, active_hand = $2"):
            self.store.deck_state["current_round"] = int(args[0])
            raw_hand = args[1]
            self.store.deck_state["active_hand"] = json.loads(raw_hand) if isinstance(raw_hand, str) else raw_hand
            self.store.deck_state["updated_at"] = datetime.now(timezone.utc)
            return "UPDATE 1"
        if norm.startswith("UPDATE secret_cards SET last_drawn_round = 0"):
            for c in self.store.cards:
                c["last_drawn_round"] = 0
            return f"UPDATE {len(self.store.cards)}"
        if norm.startswith("UPDATE secret_deck_state SET current_round = 0, active_hand = NULL"):
            self.store.deck_state["current_round"] = 0
            self.store.deck_state["active_hand"] = None
            self.store.deck_state["updated_at"] = datetime.now(timezone.utc)
            return "UPDATE 1"
        return "OK"

    async def fetchrow(self, sql: str, *args):
        norm = " ".join(sql.split())
        if "FROM secret_cards WHERE dimension = $1 AND content = $2" in norm:
            dim, content = args[0], args[1]
            for c in self.store.cards:
                if c["dimension"] == dim and c["content"] == content:
                    return dict(c)
            return None
        if norm.startswith("INSERT INTO secret_cards"):
            dim, content, enabled = args[0], args[1], bool(args[2])
            row = {
                "id": self.store.next_id,
                "dimension": dim,
                "content": content,
                "enabled": enabled,
                "last_drawn_round": 0,
                "created_at": datetime.now(timezone.utc),
            }
            self.store.next_id += 1
            self.store.cards.append(row)
            return dict(row)
        if norm.startswith("UPDATE secret_cards SET"):
            cid = int(args[-1])
            target = next((c for c in self.store.cards if c["id"] == cid), None)
            if not target:
                return None
            # 解析 SET 子句中的占位符顺序
            set_part = norm.split("SET ", 1)[1].split(" WHERE ", 1)[0]
            for idx, assignment in enumerate(set_part.split(", ")):
                col = assignment.split(" = ")[0].strip()
                target[col] = args[idx]
            return dict(target)
        if "FROM secret_deck_state WHERE id = 1" in norm:
            return {
                "current_round": self.store.deck_state["current_round"],
                "active_hand": self.store.deck_state["active_hand"],
                "updated_at": self.store.deck_state["updated_at"],
            }
        if norm.startswith("UPDATE secret_deck_state SET active_hand = NULL"):
            self.store.deck_state["active_hand"] = None
            return {"current_round": self.store.deck_state["current_round"]}
        return None

    async def fetch(self, sql: str, *args):
        norm = " ".join(sql.split())
        if "GROUP BY dimension" in norm:
            counts = {}
            for c in self.store.cards:
                d = c["dimension"]
                if d not in counts:
                    counts[d] = {"dimension": d, "total_count": 0, "enabled_count": 0}
                counts[d]["total_count"] += 1
                if c["enabled"]:
                    counts[d]["enabled_count"] += 1
            return list(counts.values())
        if norm.startswith("SELECT content FROM secret_cards WHERE dimension = $1"):
            dim = args[0]
            return [{"content": c["content"]} for c in self.store.cards if c["dimension"] == dim]
        if norm.startswith("DELETE FROM secret_cards WHERE"):
            kept = []
            deleted = []
            for c in self.store.cards:
                match = True
                p_idx = 0
                if "id = ANY(" in norm:
                    ids_set = set(int(x) for x in args[p_idx])
                    p_idx += 1
                    if c["id"] not in ids_set:
                        match = False
                if "dimension = " in norm:
                    dim_val = args[p_idx]
                    p_idx += 1
                    if c["dimension"] != dim_val:
                        match = False
                if "enabled = FALSE" in norm:
                    if c["enabled"]:
                        match = False
                if match:
                    deleted.append({"id": c["id"]})
                else:
                    kept.append(c)
            self.store.cards = kept
            return deleted
        if "FROM secret_cards" in norm:
            rows = list(self.store.cards)
            if "dimension = $1" in norm:
                rows = [r for r in rows if r["dimension"] == args[0]]
            if "enabled = TRUE" in norm:
                rows = [r for r in rows if r["enabled"]]
            if "ORDER BY id DESC" in norm:
                rows.sort(key=lambda r: r["id"], reverse=True)
            else:
                rows.sort(key=lambda r: r["id"])
            return [dict(r) for r in rows]
        return []


class FakeRequest:
    def __init__(self, body: dict, headers: dict | None = None):
        self._body = body
        self.headers = headers or {}

    async def json(self):
        return self._body


class FakeStreamResponse:
    def __init__(self, status_code: int, data: dict):
        self.status_code = status_code
        self._data = data
        self.text = json.dumps(data, ensure_ascii=False)

    def json(self):
        return self._data


class SecretCardsTests(unittest.TestCase):
    def setUp(self):
        chat_routes._ACTIVE_CHAT_COUNTS.clear()
        chat_routes._LAST_REQUEST_CACHE.clear()
        chat_routes._LAST_ENVELOPE_HASH.clear()

    def test_round_cooldown_and_oldest_fallback(self):
        # 5 张同维度启用牌，另有 1 张停用牌绝不能抽中
        candidates = [
            {"id": 1, "dimension": "play", "content": "牌1", "enabled": True, "last_drawn_round": 0},
            {"id": 2, "dimension": "play", "content": "牌2", "enabled": True, "last_drawn_round": 4},  # 最近刚抽 (cur=5, diff=1<=3)
            {"id": 3, "dimension": "play", "content": "牌3", "enabled": True, "last_drawn_round": 3},  # diff=2<=3
            {"id": 4, "dimension": "play", "content": "牌4", "enabled": True, "last_drawn_round": 2},  # diff=3<=3
            {"id": 5, "dimension": "play", "content": "牌5", "enabled": True, "last_drawn_round": 1},  # diff=4>3 -> 优先池
            {"id": 6, "dimension": "play", "content": "停用牌", "enabled": False, "last_drawn_round": 0},
        ]
        rng = random.Random(42)

        # 第 10 局要抽 2 张：优先池只有 id=1 (0) 和 id=5 (diff=9>8)，正好命中这两张
        picked_pref = db_secret_cards.select_cards_for_round(candidates, 2, current_round=10, rng=rng)
        picked_ids = {c["id"] for c in picked_pref}
        self.assertEqual(picked_ids, {1, 5})
        self.assertNotIn(6, picked_ids)

        # 第 10 局若强行要抽 4 张：优先池 2 张不够，必须按 last_drawn_round 从小到大补齐 id=4(2)、id=3(3)，排除最晚的 id=2(4)
        picked_fallback = db_secret_cards.select_cards_for_round(candidates, 4, current_round=10, rng=rng)
        self.assertEqual(len(picked_fallback), 4)
        self.assertEqual({c["id"] for c in picked_fallback}, {1, 5, 4, 3})

        # 超过可用总量（要 10 张只有 5 张启用）严禁报错，安全返回全部 5 张
        picked_over = db_secret_cards.select_cards_for_round(candidates, 10, current_round=10, rng=rng)
        self.assertEqual(len(picked_over), 5)
        self.assertEqual(db_secret_cards.select_cards_for_round([], 2, current_round=1), [])

    def test_crud_batch_import_draw_lock_clear_and_no_spoiler(self):
        store = FakePoolAndConn()
        t0 = datetime(2026, 11, 19, 10, 0, tzinfo=timezone.utc)

        async def run():
            with patch("db.core.get_pool", new=AsyncMock(return_value=store)):
                # 1. 批量导入去重 + 单条添加
                imp = await secret_routes.api_batch_import_secret_cards({
                    "dimension": "play",
                    "text": "蒙眼轻吻\n\n耳畔低语\n蒙眼轻吻\n指尖描摹",
                })
                self.assertEqual(imp["added_count"], 3)
                self.assertEqual(imp["skipped_count"], 0)

                imp_dup = await secret_routes.api_batch_import_secret_cards({
                    "dimension": "play",
                    "text": "耳畔低语\n轻咬锁骨",
                })
                self.assertEqual(imp_dup["added_count"], 1)
                self.assertEqual(imp_dup["skipped_count"], 1)

                c_pos = await secret_routes.api_create_secret_card({
                    "dimension": "position",
                    "content": "面对面拥坐",
                })
                self.assertEqual(c_pos["card"]["dimension"], "position")

                c_prop = await secret_routes.api_create_secret_card({
                    "dimension": "prop",
                    "content": "真丝发带",
                })
                prop_id = c_prop["card"]["id"]

                # 修改词条、启停开关、迁移维度
                upd = await secret_routes.api_update_secret_card(
                    prop_id,
                    {"content": "冰镇荔枝气泡", "enabled": False},
                )
                self.assertEqual(upd["card"]["content"], "冰镇荔枝气泡")
                self.assertFalse(upd["card"]["enabled"])

                # 重新启用并添加地点池
                await secret_routes.api_update_secret_card(prop_id, {"enabled": True})
                await secret_routes.api_create_secret_card({"dimension": "location", "content": "落地窗边地毯"})

                # 2. 前端点单定配比发牌 -> 防剧透铁律：绝不返回任何 content 或 cards
                draw_user = await secret_routes.api_secret_deck_draw({
                    "position": 0,
                    "play": 2,
                    "location": 0,
                    "prop": 1,
                })
                raw_json = json.dumps(draw_user, ensure_ascii=False)
                self.assertTrue(draw_user["active"])
                self.assertEqual(draw_user["total_count"], 3)
                self.assertEqual(draw_user["counts"], {"position": 0, "play": 2, "location": 0, "prop": 1})
                self.assertEqual(draw_user["current_round"], 1)
                self.assertNotIn("cards", draw_user)
                for secret_text in ("蒙眼轻吻", "耳畔低语", "指尖描摹", "轻咬锁骨", "冰镇荔枝气泡"):
                    self.assertNotIn(secret_text, raw_json)

                # 状态查询同样绝不泄露 content
                status_res = await secret_routes.api_secret_deck_status()
                status_raw = json.dumps(status_res, ensure_ascii=False)
                self.assertTrue(status_res["active"])
                self.assertNotIn("cards", status_res)
                self.assertNotIn("冰镇荔枝气泡", status_raw)

                # 3. AI 工具防打架守卫：12 小时内调用 draw_secret_cards 必须原样返回当前手牌，不重抽不递增 round
                with patch.object(shared, "DATABASE_ENABLED", True):
                    ai_res = await mcp_server.draw_secret_cards(position=1, play=0)
                self.assertTrue(ai_res["reused"])
                self.assertIn("切勿对 Ali 报幕", ai_res.get("notice", ""))
                self.assertEqual(ai_res["current_round"], 1)
                self.assertEqual(ai_res["total_count"], 3)
                self.assertEqual(len(ai_res["cards"]), 3)
                self.assertEqual(store.deck_state["current_round"], 1)

                # 4. 前端点单再抽拥有最高优先级：直接重洗覆盖并递增 round=2
                draw_user_2 = await secret_routes.api_secret_deck_draw({"count": 2})
                self.assertTrue(draw_user_2["active"])
                self.assertEqual(draw_user_2["total_count"], 2)
                self.assertEqual(draw_user_2["current_round"], 2)

                # 5. 手动清场 -> 清空 active_hand
                cleared = await secret_routes.api_secret_deck_clear()
                self.assertFalse(cleared["active"])
                self.assertEqual(cleared["total_count"], 0)
                self.assertIsNone(store.deck_state["active_hand"])

                # 6. 清场后 AI 首次调用可正常混洗抓 2 张并递增 round=3
                with patch.object(shared, "DATABASE_ENABLED", True):
                    ai_fresh = await mcp_server.draw_secret_cards()
                self.assertFalse(ai_fresh["reused"])
                self.assertEqual(ai_fresh["current_round"], 3)
                self.assertEqual(ai_fresh["total_count"], 2)

                # 7. 超过 12 小时过期后，AI 再调用会开启新一局 round=4
                expired_ts = (t0 - timedelta(hours=13)).isoformat()
                store.deck_state["active_hand"]["expires_at"] = expired_ts
                store.deck_state["active_hand"]["expires_at_ms"] = int((t0 - timedelta(hours=13)).timestamp() * 1000)
                ai_after_exp = await db_secret_cards.draw_secret_cards(
                    count=2,
                    source="ai",
                    force_redraw=False,
                    now_utc=t0,
                )
                self.assertFalse(ai_after_exp["reused"])
                self.assertEqual(ai_after_exp["current_round"], 4)

                # 8. 批量清理停用项测试
                await secret_routes.api_update_secret_card(prop_id, {"enabled": False})
                bdel = await secret_routes.api_batch_delete_secret_cards(
                    {"dimension": "prop", "disabled_only": True}
                )
                self.assertEqual(bdel["deleted_count"], 1)

                # 9. 一键重置翻牌历史：所有牌 last_drawn_round 归零，current_round 归零，active_hand 清空
                reset_res = await secret_routes.api_secret_deck_reset_history()
                self.assertEqual(reset_res["status"], "ok")
                self.assertEqual(reset_res["current_round"], 0)
                self.assertFalse(reset_res["active"])
                self.assertTrue(all(c["last_drawn_round"] == 0 for c in store.cards))

        asyncio.run(run())

    def test_gateway_dynamic_injection_zero_cache_break_and_auto_wake_isolation(self):
        store = FakePoolAndConn()
        anchor_user_text = "今晚月色不错，过来抱抱"
        anchor_hash = db_secret_cards.compute_anchor_text_hash(anchor_user_text)
        active_hand = {
            "cards": [
                {"id": 1, "dimension": "play", "dimension_label": "玩法", "content": "轻描背脊"},
                {"id": 2, "dimension": "prop", "dimension_label": "道具", "content": "温热香薰精油"},
            ],
            "counts": {"position": 0, "play": 1, "location": 0, "prop": 1},
            "total_count": 2,
            "round": 1,
            "source": "ai",
            "anchor_message_id": 101,
            "anchor_text_hash": anchor_hash,
            "drawn_at": datetime.now(timezone.utc).isoformat(),
            "expires_at": (datetime.now(timezone.utc) + timedelta(hours=2)).isoformat(),
            "expires_at_ms": int((datetime.now(timezone.utc) + timedelta(hours=2)).timestamp() * 1000),
        }
        store.deck_state["active_hand"] = active_hand

        # 构造 DB 历史：包含早期轮次、锚定抽牌轮次(id=101)、以及后续轮次
        db_history_with_anchor = [
            {"id": 100, "role": "user", "content": "早安", "created_at": datetime.now(timezone.utc)},
            {"id": 1001, "role": "assistant", "content": "早安呀。", "created_at": datetime.now(timezone.utc)},
            {"id": 101, "role": "user", "content": anchor_user_text, "created_at": datetime.now(timezone.utc)},
            {
                "id": 102,
                "role": "assistant",
                "content": None,
                "metadata": json.dumps({
                    "tool_calls": [
                        {"id": "tc_draw_1", "type": "function", "function": {"name": "draw_secret_cards", "arguments": "{}"}}
                    ]
                }),
                "created_at": datetime.now(timezone.utc),
            },
            {
                "id": 103,
                "role": "tool",
                "content": json.dumps({"blind_box": True, "active": True, "cards": active_hand["cards"]}, ensure_ascii=False),
                "metadata": json.dumps({"tool_call_id": "tc_draw_1", "name": "draw_secret_cards"}),
                "created_at": datetime.now(timezone.utc),
            },
            {"id": 104, "role": "assistant", "content": "好呀，过来。", "created_at": datetime.now(timezone.utc)},
        ]
        # 抽牌当轮的 DB 历史（最后一条是 assistant(tool_calls)，等待 tool 结果）
        db_history_draw_turn = db_history_with_anchor[:4]
        # 锚点已滑出窗口的 DB 历史（不包含 id=101，也没有 anchor_user_text）
        db_history_slid_out = [
            {"id": 201, "role": "user", "content": "聊点别的吧", "created_at": datetime.now(timezone.utc)},
            {"id": 202, "role": "assistant", "content": "好呀。", "created_at": datetime.now(timezone.utc)},
        ]

        tools_with_secret = [
            {"type": "function", "function": {"name": "search_web", "parameters": {}}},
            {"type": "function", "function": {"name": "draw_secret_cards", "parameters": {}}},
        ]

        captured_bodies: list[dict] = []

        async def fake_post(client, url, api_key, body, **kwargs):
            captured_bodies.append(json.loads(json.dumps(body, ensure_ascii=False)))
            return FakeStreamResponse(
                200,
                {
                    "choices": [{"message": {"role": "assistant", "content": "抱住你。"}}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
                },
            )

        mock_get_msgs = AsyncMock(side_effect=[
            (db_history_draw_turn, None, 0, False),    # 1) 抽牌当轮 tool-result
            (db_history_with_anchor, None, 0, False),  # 2) 次轮正常聊天
            (db_history_with_anchor, None, 0, False),  # 3) 自动唤醒通道
            (db_history_with_anchor, None, 0, False),  # 4) Worker 头透传（仅带 hash）
            (db_history_slid_out, None, 0, False),     # 5) 锚点滑出上下文窗口
        ])

        async def run():
            with patch("db.core.get_pool", new=AsyncMock(return_value=store)), \
                 patch.object(shared, "API_KEY", "k-test"), \
                 patch.object(shared, "DATABASE_ENABLED", True), \
                 patch.object(shared, "MEMORY_ENABLED", False), \
                 patch.object(shared, "CACHE_PARTITION_ENABLED", True), \
                 patch.object(shared, "CACHE_PARTITION_X", 10), \
                 patch.object(shared, "PARTITION_SESSION_ID", "s1"), \
                 patch.object(shared, "get_system_prompt", new=AsyncMock(return_value="STATIC_SYS")), \
                 patch("db.conversations.get_partition_conversation_messages", new=mock_get_msgs), \
                 patch("db.conversations.get_session_cache_state", new=AsyncMock(return_value={"summary_parts": [], "a_start_round": 0})), \
                 patch("db.conversations.save_session_envelope_snapshot", new=AsyncMock()), \
                 patch("memory_pipeline.build_conversation_recall_text", new=AsyncMock(return_value=("", [], []))), \
                 patch.object(chat_routes, "_post_chat_completion_with_429_retry", side_effect=fake_post):

                # 1) 抽牌当轮（tool result 请求）：当轮已有 Tool Result 返回牌面，不重复拼接 <secret_wish_hint>
                req_draw_turn = FakeRequest(
                    body={
                        "model": "claude-sonnet-4-5",
                        "stream": False,
                        "tools": tools_with_secret,
                        "messages": [
                            {"role": "user", "content": anchor_user_text},
                            {"role": "tool", "tool_call_id": "tc_draw_1", "content": json.dumps({"blind_box": True, "active": True, "cards": active_hand["cards"]}, ensure_ascii=False)},
                        ],
                    },
                    headers={},
                )
                await chat_routes._chat_completions_inner(req_draw_turn)

                # 2) 次轮真人用户正常聊天请求：定点挂载在锚定历史 user 消息末尾，最新 user 消息保持干净
                req_human = FakeRequest(
                    body={
                        "model": "claude-sonnet-4-5",
                        "stream": False,
                        "tools": tools_with_secret,
                        "messages": [{"role": "user", "content": "嗯，然后呢？"}],
                    },
                    headers={},
                )
                await chat_routes._chat_completions_inner(req_human)

                # 3) 自动唤醒通道请求（带 X-Pawwake-Source: cron）：隔离暗牌手牌注入，但保留完整 tools 声明以对齐前缀缓存
                req_cron = FakeRequest(
                    body={
                        "model": "claude-sonnet-4-5",
                        "stream": False,
                        "tools": tools_with_secret,
                        "messages": [{"role": "user", "content": "后台巡检"}],
                    },
                    headers={"X-Pawwake-Source": "cron"},
                )
                await chat_routes._chat_completions_inner(req_cron)

                # 4) Worker 透传 X-Secret-Active-Hand 请求头场景（模拟仅有 anchor_text_hash，无 PG anchor_message_id）
                hdr_hand = {k: v for k, v in active_hand.items() if k != "anchor_message_id"}
                hdr_b64 = base64.b64encode(json.dumps(hdr_hand, ensure_ascii=False).encode("utf-8")).decode("ascii")
                store.deck_state["active_hand"] = None
                req_worker_hdr = FakeRequest(
                    body={
                        "model": "claude-sonnet-4-5",
                        "stream": False,
                        "tools": tools_with_secret,
                        "messages": [{"role": "user", "content": "再靠过来一点"}],
                    },
                    headers={"X-Secret-Active-Hand": hdr_b64},
                )
                await chat_routes._chat_completions_inner(req_worker_hdr)

                # 5) 锚点历史消息已滑出上下文窗口：自然停止注入，绝不 fallback 到最新消息
                req_slid_out = FakeRequest(
                    body={
                        "model": "claude-sonnet-4-5",
                        "stream": False,
                        "tools": tools_with_secret,
                        "messages": [{"role": "user", "content": "现在几点啦"}],
                    },
                    headers={"X-Secret-Active-Hand": hdr_b64},
                )
                await chat_routes._chat_completions_inner(req_slid_out)

        asyncio.run(run())

        self.assertEqual(len(captured_bodies), 5)
        draw_turn_body, human_body, cron_body, hdr_body, slid_body = captured_bodies

        # 验证 1：抽牌当轮不重复拼接暗牌灵感旁白
        draw_turn_text = json.dumps(draw_turn_body["messages"], ensure_ascii=False)
        self.assertNotIn("[心底藏着的暗牌灵感：", draw_turn_text)
        self.assertNotIn("<secret_wish_hint>", draw_turn_text)

        # 验证 2：次轮静态 System Prompt 与前缀一字未改；暗牌灵感精准挂在锚定历史 user 消息末尾，最新 user 消息不含灵感旁白
        self.assertEqual(human_body["messages"][0]["role"], "system")
        self.assertEqual(human_body["messages"][0]["content"][0]["text"], "STATIC_SYS")
        human_anchor_msg = next(
            m for m in human_body["messages"]
            if m.get("role") == "user" and anchor_user_text in json.dumps(m, ensure_ascii=False)
        )
        human_anchor_text = json.dumps(human_anchor_msg, ensure_ascii=False)
        self.assertIn("[心底藏着的暗牌灵感：", human_anchor_text)
        self.assertNotIn("<secret_wish_hint>", human_anchor_text)
        self.assertIn("失控沉沦与阿狸双向投入，而非单向炫技", human_anchor_text)
        self.assertIn("轻描背脊", human_anchor_text)
        self.assertIn("温热香薰精油", human_anchor_text)
        human_latest_text = json.dumps(human_body["messages"][-1], ensure_ascii=False)
        self.assertIn("[此刻时间：", human_latest_text)
        self.assertNotIn("<gateway_context>", human_latest_text)
        self.assertNotIn("[心底藏着的暗牌灵感：", human_latest_text)
        self.assertEqual([t["function"]["name"] for t in human_body["tools"]], ["search_web", "draw_secret_cards"])

        # 验证 3：自动唤醒通道不注入暗牌手牌，且顶层 tools 与主聊天保持一致以对齐前缀缓存
        cron_full_text = json.dumps(cron_body["messages"], ensure_ascii=False)
        self.assertNotIn("[心底藏着的暗牌灵感：", cron_full_text)
        cron_anchor_msg = next(
            m for m in cron_body["messages"]
            if m.get("role") == "user" and anchor_user_text in json.dumps(m, ensure_ascii=False)
        )
        self.assertNotIn("轻描背脊", json.dumps(cron_anchor_msg, ensure_ascii=False))
        self.assertNotIn("温热香薰精油", json.dumps(cron_anchor_msg, ensure_ascii=False))
        self.assertEqual([t["function"]["name"] for t in cron_body["tools"]], ["search_web", "draw_secret_cards"])

        # 验证 4：Worker 头透传（仅靠 anchor_text_hash）也能精准挂载到历史锚定 user 消息，而非最新消息
        hdr_anchor_msg = next(
            m for m in hdr_body["messages"]
            if m.get("role") == "user" and anchor_user_text in json.dumps(m, ensure_ascii=False)
        )
        self.assertIn("[心底藏着的暗牌灵感：", json.dumps(hdr_anchor_msg, ensure_ascii=False))
        self.assertNotIn("[心底藏着的暗牌灵感：", json.dumps(hdr_body["messages"][-1], ensure_ascii=False))

        # 验证 5：锚点消息滑出上下文窗口后，停止注入，绝不 fallback 到最新消息
        self.assertNotIn("[心底藏着的暗牌灵感：", json.dumps(slid_body["messages"], ensure_ascii=False))

    def test_heartbeat_service_hides_and_blocks_draw_secret_cards(self):
        # 1) execute_background_tool_call 拦截 draw_secret_cards
        res_text = asyncio.run(
            heartbeat_service.execute_background_tool_call({
                "id": "tc_1",
                "function": {"name": "draw_secret_cards", "arguments": "{}"},
            })
        )
        parsed = json.loads(res_text)
        self.assertIn("禁用", parsed["error"])

        # 2) _run_heartbeat_tick_locked 保留 snapshot_tools（含 draw_secret_cards）以对齐主聊天前缀缓存，绝不注入 secret_wish_hint，由执行层拦截
        now = datetime(2026, 11, 19, 6, 0, tzinfo=timezone.utc)
        snapshot = {
            "client_system_text": "client sys",
            "tools": [
                {"type": "function", "function": {"name": "search_web", "parameters": {}}},
                {"type": "function", "function": {"name": "draw_secret_cards", "parameters": {}}},
            ],
            "model": "google/gemini-3.5-flash",
        }
        sent_bodies = []

        async def fake_hb_post(client, url, api_key, body, **kwargs):
            sent_bodies.append(body)
            return FakeStreamResponse(200, {"choices": [{"message": {"role": "assistant", "content": "[SILENT]"}}]})

        async def run_hb():
            with patch.object(shared, "DATABASE_ENABLED", True), \
                 patch.object(shared, "HEARTBEAT_ENABLED", True), \
                 patch.object(shared, "API_KEY", "k-test"), \
                 patch.object(shared, "CACHE_PARTITION_ENABLED", True), \
                 patch.object(shared, "CACHE_PARTITION_X", 10), \
                 patch.object(shared, "get_system_prompt", new=AsyncMock(return_value="SYS")), \
                 patch.object(heartbeat_service, "resolve_target_session_id", new=AsyncMock(return_value="s1")), \
                 patch.object(heartbeat_service, "evaluate_heartbeat_gate", new=AsyncMock(return_value={
                     "allowed": True,
                     "now_utc": now,
                     "now_local": heartbeat_service._to_local_dt(now),
                     "elapsed_minutes": 60.0,
                     "interaction_gap_minutes": 60.0,
                     "unread_proactive_chat": 0,
                     "has_due_alarm": False,
                     "due_alarm": None,
                     "stats": {"latest_id": 10},
                 })), \
                 patch.object(heartbeat_service, "fetch_local_weather", new=AsyncMock(return_value="")), \
                 patch("db.conversations.get_session_envelope_snapshot", new=AsyncMock(return_value=snapshot)), \
                 patch("db.conversations.get_active_proactive_topics", new=AsyncMock(return_value=[])), \
                 patch("db.conversations.get_partition_conversation_messages", new=AsyncMock(return_value=([], None, 0, False))), \
                 patch("db.conversations.get_session_cache_state", new=AsyncMock(return_value={"summary_parts": [], "a_start_round": 0})), \
                 patch("db.conversations.record_heartbeat_attempt", new=AsyncMock()), \
                 patch.object(chat_routes, "_post_chat_completion_with_429_retry", side_effect=fake_hb_post):
                return await heartbeat_service.run_heartbeat_tick(now_utc=now)

        res = asyncio.run(run_hb())
        self.assertEqual(res["status"], "silent")
        self.assertEqual(len(sent_bodies), 1)
        hb_tool_names = [t["function"]["name"] for t in sent_bodies[0]["tools"]]
        self.assertEqual(hb_tool_names, ["search_web", "draw_secret_cards"])
        self.assertNotIn("<secret_wish_hint>", json.dumps(sent_bodies[0]["messages"], ensure_ascii=False))

    def test_anchor_edge_cases_race_duplicate_and_manual_zero_cache_break(self):
        import partition_engine

        # 1) 落库竞态保护：传入 anchor_text_hash 但 DB 中尚未落库匹配行时，绝不回退到上一轮旧消息 id
        class FakeRaceConn:
            async def fetch(self, sql, *args):
                return [{"id": 99, "content": "上一轮旧消息"}]

        u1_hash = db_secret_cards.compute_anchor_text_hash("本轮刚发的新消息")
        resolved_id, resolved_hash = asyncio.run(
            db_secret_cards._resolve_latest_user_anchor(
                FakeRaceConn(),
                session_id="s1",
                anchor_text_hash=u1_hash,
            )
        )
        self.assertIsNone(resolved_id)
        self.assertEqual(resolved_hash, u1_hash)

        # 2) 重复短句防漂移：第 3 轮与第 6 轮都发了“嗯”，仅靠 hash 必须锁定 drawn_at 之前的第 3 轮，不漂移到第 6 轮
        t_draw = datetime(2026, 12, 11, 12, 0, 0, tzinfo=timezone.utc)
        short_hash = db_secret_cards.compute_anchor_text_hash("嗯")
        dup_msgs = [
            {"id": 301, "role": "user", "content": "嗯", "created_at": t_draw - timedelta(seconds=2)},
            {"id": 302, "role": "assistant", "content": "怎么了？", "created_at": t_draw + timedelta(seconds=5)},
            {"id": 601, "role": "user", "content": "嗯", "created_at": t_draw + timedelta(minutes=3)},
            {"id": 602, "role": "assistant", "content": "乖。", "created_at": t_draw + timedelta(minutes=3, seconds=5)},
        ]
        matched_out = {}
        patched_msgs, hit = partition_engine.inject_secret_wish_hint_on_anchor(
            dup_msgs,
            "<secret_wish_hint>测试灵感</secret_wish_hint>",
            {
                "anchor_text_hash": short_hash,
                "drawn_at": t_draw.isoformat(),
            },
            exclude_last_round=False,
            matched_anchor_out=matched_out,
        )
        self.assertTrue(hit)
        self.assertIn("<secret_wish_hint>", patched_msgs[0]["content"])
        self.assertNotIn("<secret_wish_hint>", patched_msgs[2]["content"])
        self.assertEqual(matched_out.get("anchor_message_id"), 301)

        # 3) 空白折叠对齐：多模态换行 vs 空格算出一致的 anchor_text_hash
        self.assertEqual(
            db_secret_cards.compute_anchor_text_hash([{"type": "text", "text": "第一行"}, {"type": "text", "text": "第二行"}]),
            db_secret_cards.compute_anchor_text_hash("第一行 第二行"),
        )

        # 4) 手动点单抽牌（source == "user"）零历史缓存破坏：首轮落锚在新消息 U11，历史 U10 纹丝不动；次轮 U12 时固化在历史 U11 上
        store = FakePoolAndConn()
        t_manual = datetime.now(timezone.utc)
        manual_hand = {
            "cards": [{"id": 1, "dimension": "play", "dimension_label": "玩法", "content": "轻描背脊"}],
            "counts": {"position": 0, "play": 1, "location": 0, "prop": 0},
            "total_count": 1,
            "round": 5,
            "source": "user",
            "drawn_at": t_manual.isoformat(),
            "expires_at": (t_manual + timedelta(hours=2)).isoformat(),
            "expires_at_ms": int((t_manual + timedelta(hours=2)).timestamp() * 1000),
        }
        store.deck_state["active_hand"] = dict(manual_hand)
        hdr_manual_b64 = base64.b64encode(json.dumps(manual_hand, ensure_ascii=False).encode("utf-8")).decode("ascii")

        hist_before_u11 = [
            {"id": 10, "role": "user", "content": "上一轮旧消息U10", "created_at": t_manual - timedelta(minutes=2)},
            {"id": 11, "role": "assistant", "content": "上一轮回复A10", "created_at": t_manual - timedelta(minutes=1)},
        ]
        hist_after_u11 = hist_before_u11 + [
            {"id": 12, "role": "user", "content": "抽完啦，来吧U11", "created_at": t_manual + timedelta(seconds=3)},
            {"id": 13, "role": "assistant", "content": "好呀A11", "created_at": t_manual + timedelta(seconds=8)},
        ]

        captured: list[dict] = []

        async def fake_post(client, url, api_key, body, **kwargs):
            captured.append(json.loads(json.dumps(body, ensure_ascii=False)))
            return FakeStreamResponse(
                200,
                {
                    "choices": [{"message": {"role": "assistant", "content": "抱住你。"}}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
                },
            )

        mock_get_msgs = AsyncMock(side_effect=[
            (hist_before_u11, None, 0, False),
            (hist_after_u11, None, 0, False),
        ])

        async def run_manual():
            with patch("db.core.get_pool", new=AsyncMock(return_value=store)), \
                 patch.object(shared, "API_KEY", "k-test"), \
                 patch.object(shared, "DATABASE_ENABLED", True), \
                 patch.object(shared, "MEMORY_ENABLED", False), \
                 patch.object(shared, "CACHE_PARTITION_ENABLED", True), \
                 patch.object(shared, "CACHE_PARTITION_X", 10), \
                 patch.object(shared, "PARTITION_SESSION_ID", "s1"), \
                 patch.object(shared, "get_system_prompt", new=AsyncMock(return_value="STATIC_SYS")), \
                 patch("db.conversations.get_partition_conversation_messages", new=mock_get_msgs), \
                 patch("db.conversations.get_session_cache_state", new=AsyncMock(return_value={"summary_parts": [], "a_start_round": 0})), \
                 patch("db.conversations.save_session_envelope_snapshot", new=AsyncMock()), \
                 patch("memory_pipeline.build_conversation_recall_text", new=AsyncMock(return_value=("", [], []))), \
                 patch.object(chat_routes, "_post_chat_completion_with_429_retry", side_effect=fake_post):

                # 第 11 轮：手动抽牌后发 U11（Worker 头无 anchor）
                req_u11 = FakeRequest(
                    body={"model": "claude-sonnet-4-5", "stream": False, "messages": [{"role": "user", "content": "抽完啦，来吧U11"}]},
                    headers={"X-Secret-Active-Hand": hdr_manual_b64},
                )
                await chat_routes._chat_completions_inner(req_u11)

                # 第 12 轮：发 U12（Worker 头依然无 anchor，应从 DB 合并已锁定的 U11 锚点并回填 id=12）
                req_u12 = FakeRequest(
                    body={"model": "claude-sonnet-4-5", "stream": False, "messages": [{"role": "user", "content": "继续呀U12"}]},
                    headers={"X-Secret-Active-Hand": hdr_manual_b64},
                )
                await chat_routes._chat_completions_inner(req_u12)

        asyncio.run(run_manual())

        self.assertEqual(len(captured), 2)
        u11_body, u12_body = captured

        # 第 11 轮：历史 U10 纹丝不动（0 缓存破坏），暗牌灵感挂在 U11 末尾
        u10_in_r11 = next(m for m in u11_body["messages"] if "上一轮旧消息U10" in json.dumps(m, ensure_ascii=False))
        self.assertNotIn("[心底藏着的暗牌灵感：", json.dumps(u10_in_r11, ensure_ascii=False))
        self.assertIn("[心底藏着的暗牌灵感：", json.dumps(u11_body["messages"][-1], ensure_ascii=False))

        # 第 12 轮：历史 U10 依然干净，历史 U11 末尾固化挂载暗牌灵感，最新 U12 保持干净，且 DB 已回填 anchor_message_id=12
        u10_in_r12 = next(m for m in u12_body["messages"] if "上一轮旧消息U10" in json.dumps(m, ensure_ascii=False))
        u11_in_r12 = next(m for m in u12_body["messages"] if "抽完啦，来吧U11" in json.dumps(m, ensure_ascii=False))
        self.assertNotIn("[心底藏着的暗牌灵感：", json.dumps(u10_in_r12, ensure_ascii=False))
        self.assertIn("[心底藏着的暗牌灵感：", json.dumps(u11_in_r12, ensure_ascii=False))
        self.assertNotIn("[心底藏着的暗牌灵感：", json.dumps(u12_body["messages"][-1], ensure_ascii=False))
        self.assertEqual(store.deck_state["active_hand"].get("anchor_message_id"), 12)

    def test_extract_plain_user_text_strips_both_new_and_legacy_time_prefix(self):
        self.assertEqual(
            db_secret_cards.extract_plain_user_text("[此刻时间：2026年12月18日 23:34 星期五]\n\n[摸头] 抱抱我"),
            "[摸头] 抱抱我",
        )
        self.assertEqual(
            db_secret_cards.extract_plain_user_text("<gateway_context>当下时刻：2026年12月18日</gateway_context>\n\n抱抱我"),
            "抱抱我",
        )



if __name__ == "__main__":
    unittest.main()
