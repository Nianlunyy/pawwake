"""Unit tests for Showcase Shelf (Diary / Letter) and Heartbeat integration."""

import unittest
from datetime import datetime, timedelta, timezone

import heartbeat_service
from db import shelf as db_shelf


class TestShelfHelpers(unittest.TestCase):
    def test_parse_diary_entries_and_strip_removes_secret_tags(self):
        raw = (
            "先给你发一条晚安微信呀～\n"
            '<diary_entry kind="letter" title="雨夜小信" mood="想念" '
            'visibility="private" unlock_mode="both" unlock_at="+12h" '
            'passcode="小狐狸" hint="我最常叫你的昵称">'
            "这是藏在信封里的悄悄话，阿狸晚安。"
            "</diary_entry>\n"
            "明天见！"
        )
        entries, remaining = heartbeat_service.parse_diary_entries_and_strip(raw)
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["item_type"], "letter")
        self.assertEqual(entries[0]["title"], "雨夜小信")
        self.assertEqual(entries[0]["mood"], "想念")
        self.assertEqual(entries[0]["visibility"], "private")
        self.assertEqual(entries[0]["unlock_mode"], "both")
        self.assertEqual(entries[0]["unlock_at"], "+12h")
        self.assertEqual(entries[0]["passcode"], "小狐狸")
        self.assertEqual(entries[0]["passcode_hint"], "我最常叫你的昵称")
        self.assertIn("悄悄话", entries[0]["content"])
        # 正文与暗号绝不能泄露到剩余聊天文本中
        self.assertNotIn("悄悄话", remaining)
        self.assertNotIn("小狐狸", remaining)
        self.assertNotIn("<diary_entry", remaining)
        self.assertIn("晚安微信", remaining)
        self.assertIn("明天见", remaining)

    def test_build_heartbeat_tail_note_diary_quota_and_switch(self):
        now_local = datetime(2026, 12, 28, 21, 0, tzinfo=timezone(timedelta(hours=8)))
        note_on = heartbeat_service.build_heartbeat_tail_note(
            now_local,
            60,
            diary_enabled=True,
            daily_diary_count=1,
            diary_daily_limit=2,
        )
        self.assertIn("<diary_entry", note_on)
        self.assertIn("1/2", note_on)

        note_off = heartbeat_service.build_heartbeat_tail_note(
            now_local,
            60,
            diary_enabled=False,
            daily_diary_count=0,
            diary_daily_limit=2,
        )
        self.assertNotIn("<diary_entry", note_off)

        note_full = heartbeat_service.build_heartbeat_tail_note(
            now_local,
            60,
            diary_enabled=True,
            daily_diary_count=2,
            diary_daily_limit=2,
        )
        self.assertNotIn("<diary_entry", note_full)

    def test_passcode_generation_and_normalization(self):
        code = db_shelf.generate_random_passcode(6)
        self.assertEqual(len(code), 6)
        self.assertEqual(
            db_shelf.normalize_passcode_for_compare("  AbC 123　"),
            db_shelf.normalize_passcode_for_compare("abc123"),
        )

    def test_parse_unlock_at_relative_and_iso(self):
        base = datetime(2026, 12, 28, 12, 0, tzinfo=timezone.utc)
        dt_rel = db_shelf.parse_unlock_at("+12h", now_utc=base)
        self.assertEqual(dt_rel, base + timedelta(hours=12))

        # Naive ISO assumed Asia/Shanghai (UTC+8)
        dt_iso = db_shelf.parse_unlock_at("2026-12-29 22:00", now_utc=base)
        self.assertEqual(dt_iso, datetime(2026, 12, 29, 14, 0, tzinfo=timezone.utc))

    def test_serialize_locked_item_never_leaks_content_or_passcode(self):
        now = datetime(2026, 12, 28, 12, 0, tzinfo=timezone.utc)
        row = {
            "id": 7,
            "item_type": "letter",
            "source": "heartbeat",
            "session_id": "s1",
            "title": "跨年密信",
            "content": "绝密正文内容",
            "mood": "期待",
            "visibility": "private",
            "unlock_mode": "both",
            "unlock_at": now + timedelta(hours=6),
            "passcode_plain": "SECRET99",
            "passcode_hint": "猜猜暗号",
            "is_unlocked": False,
            "unlocked_at": None,
            "unlock_method": "",
            "is_read": False,
            "is_pinned": False,
            "media_url": "https://example.com/secret.png",
            "render_kind": "",
            "payload_json": {"secret": 1},
            "created_at": now,
            "updated_at": now,
        }
        safe = db_shelf._serialize_shelf_item(row, now_utc=now, include_secret=False)
        self.assertTrue(safe["locked"])
        self.assertEqual(safe["content"], "")
        self.assertEqual(safe["preview"], "")
        self.assertEqual(safe["media_url"], "")
        self.assertIsNone(safe["payload"])
        self.assertNotIn("passcode", safe)
        self.assertTrue(safe["can_unlock_by_password"])
        self.assertTrue(safe["can_unlock_by_time"])
        self.assertEqual(safe["remaining_seconds"], 6 * 3600)

        # 到点后自动解锁
        after_due = db_shelf._serialize_shelf_item(row, now_utc=now + timedelta(hours=7), include_secret=False)
        self.assertFalse(after_due["locked"])
        self.assertEqual(after_due["content"], "绝密正文内容")
        self.assertNotIn("passcode", after_due)

        # AI 钥匙查询接口才允许看到 passcode
        for_ai = db_shelf._serialize_shelf_item(row, now_utc=now, include_secret=True)
        self.assertEqual(for_ai["passcode"], "SECRET99")

    def test_build_dedupe_key_stability_and_payload_sanitization(self):
        # 相同图片路径（即使带不同 query）产生同一防重指纹
        k1 = db_shelf.build_dedupe_key(
            item_type="image",
            media_url="/api/media/gen/20261229/abc.png?v=1",
        )
        k2 = db_shelf.build_dedupe_key(
            item_type="image",
            media_url="/api/media/gen/20261229/abc.png#hash",
        )
        self.assertEqual(k1, "img:/api/media/gen/20261229/abc.png")
        self.assertEqual(k1, k2)

        # 相同画作源码在不同换行符下产生同一指纹
        a1 = db_shelf.build_dedupe_key(
            item_type="drawing",
            render_kind="pencil-crayon",
            content="Crayon.draw();\r\n// ok",
        )
        a2 = db_shelf.build_dedupe_key(
            item_type="drawing",
            render_kind="pencil-crayon",
            content="Crayon.draw();\n// ok",
        )
        self.assertEqual(a1, a2)
        self.assertTrue(a1.startswith("art:pencil-crayon:"))

        # 缩略图安全清洗：拒绝非 data:image/ 和超大体积
        clean_ok = db_shelf._sanitize_collect_payload(
            {
                "prompt": "雪夜里的橘猫",
                "thumb_data_url": "data:image/webp;base64,UklGRh4AAABXRUJQ",
                "unknown_field": "drop_me",
            }
        )
        self.assertEqual(clean_ok["prompt"], "雪夜里的橘猫")
        self.assertIn("thumb_data_url", clean_ok)
        self.assertNotIn("unknown_field", clean_ok)

        clean_bad = db_shelf._sanitize_collect_payload(
            {
                "thumb_data_url": "javascript:alert(1)",
            }
        )
        self.assertIsNone(clean_bad)

        clean_huge = db_shelf._sanitize_collect_payload(
            {
                "thumb_data_url": "data:image/webp;base64," + ("A" * (db_shelf.MAX_THUMB_DATA_URL_CHARS + 10)),
            }
        )
        self.assertIsNone(clean_huge)


class _FakeConn:
    """轻量内存模拟连接，用于验证 collect_shelf_item 防重与软删除墓碑。"""

    def __init__(self, rows_store):
        self.rows = rows_store
        self.next_id = 100

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def fetchrow(self, sql, *args):
        q = " ".join(sql.split())
        if q.startswith("SELECT * FROM shelf_items WHERE dedupe_key = $1"):
            dk = args[0]
            for r in self.rows.values():
                if r["dedupe_key"] == dk:
                    return dict(r)
            return None
        if q.startswith("SELECT id, dedupe_key, deleted_at FROM shelf_items WHERE id = $1"):
            r = self.rows.get(args[0])
            return dict(r) if r else None
        if q.startswith("INSERT INTO shelf_items"):
            dk = args[9]
            for r in self.rows.values():
                if r["dedupe_key"] == dk and dk != "":
                    return None
            self.next_id += 1
            now = args[5]
            item_created = args[10] if len(args) > 10 else now
            row = {
                "id": self.next_id,
                "item_type": args[0],
                "source": args[1],
                "session_id": args[2],
                "title": args[3],
                "content": args[4],
                "mood": "",
                "visibility": "public",
                "unlock_mode": "none",
                "unlock_at": None,
                "passcode_plain": "",
                "passcode_hint": "",
                "is_unlocked": True,
                "unlocked_at": item_created,
                "unlock_method": "public",
                "is_read": True,
                "is_pinned": False,
                "media_url": args[6],
                "render_kind": args[7],
                "payload_json": args[8],
                "dedupe_key": dk,
                "deleted_at": None,
                "created_at": item_created,
                "updated_at": now,
            }
            self.rows[row["id"]] = row
            return dict(row)
        if q.startswith("UPDATE shelf_items SET content = $2, payload_json = $3"):
            r = self.rows[args[0]]
            r["content"] = args[1]
            r["payload_json"] = args[2]
            r["updated_at"] = args[3]
            return dict(r)
        if q.startswith("UPDATE shelf_items SET deleted_at = NULL"):
            r = self.rows[args[0]]
            r["deleted_at"] = None
            r["title"] = args[4]
            r["content"] = args[5]
            r["media_url"] = args[6]
            r["render_kind"] = args[7]
            r["payload_json"] = args[8]
            r["updated_at"] = args[9]
            return dict(r)
        return None

    async def execute(self, sql, *args):
        q = " ".join(sql.split())
        if q.startswith("UPDATE shelf_items SET deleted_at = $2"):
            r = self.rows.get(args[0])
            if r and r["deleted_at"] is None:
                r["deleted_at"] = args[1]
                r["title"] = ""
                r["content"] = ""
                r["media_url"] = ""
                r["payload_json"] = None
                return "UPDATE 1"
            return "UPDATE 0"
        if q.startswith("DELETE FROM shelf_items WHERE id = $1"):
            if args[0] in self.rows:
                del self.rows[args[0]]
                return "DELETE 1"
            return "DELETE 0"
        return "OK"


class _FakePool:
    def __init__(self):
        self.rows = {}

    def acquire(self):
        return _FakeConn(self.rows)


class TestShelfCollectDedupeAndTombstone(unittest.IsolatedAsyncioTestCase):
    async def test_collect_dedupe_backfill_and_tombstone_prevents_resurrection(self):
        from unittest.mock import AsyncMock, patch

        fake_pool = _FakePool()
        now = datetime(2026, 12, 29, 3, 0, tzinfo=timezone.utc)

        with patch.object(db_shelf, "ensure_shelf_table", new=AsyncMock()), patch.object(
            db_shelf.db_core, "get_pool", new=AsyncMock(return_value=fake_pool)
        ):
            # 1. 首次自动收录 AI 生图
            r1 = await db_shelf.collect_shelf_item(
                item_type="image",
                title="雪夜橘猫",
                media_url="/api/media/gen/20261229/cat.png",
                render_kind="ai-image",
                now_utc=now,
            )
            self.assertEqual(r1["status"], "created")
            self.assertTrue(r1["collected"])
            item_id = r1["item"]["id"]

            # 2. 再次收录同一张图（带补全缩略图）→ 不新建，仅补全 payload
            r2 = await db_shelf.collect_shelf_item(
                item_type="image",
                title="雪夜橘猫",
                media_url="/api/media/gen/20261229/cat.png",
                render_kind="ai-image",
                payload={"thumb_data_url": "data:image/webp;base64,UklGRh4AAABXRUJQ"},
                now_utc=now,
            )
            self.assertEqual(r2["status"], "exists")
            self.assertFalse(r2["collected"])
            self.assertEqual(r2["item"]["id"], item_id)
            self.assertEqual(len(fake_pool.rows), 1)
            self.assertEqual(r2["item"]["payload"]["thumb_data_url"], "data:image/webp;base64,UklGRh4AAABXRUJQ")

            # 2b. 更高版本的 thumb_v 允许覆盖旧缩略图
            r2b = await db_shelf.collect_shelf_item(
                item_type="image",
                title="雪夜橘猫",
                media_url="/api/media/gen/20261229/cat.png",
                render_kind="ai-image",
                payload={"thumb_data_url": "data:image/webp;base64,NEWV2THUMB", "thumb_v": 2},
                now_utc=now,
            )
            self.assertEqual(r2b["status"], "exists")
            self.assertEqual(r2b["item"]["payload"]["thumb_data_url"], "data:image/webp;base64,NEWV2THUMB")
            self.assertEqual(r2b["item"]["payload"]["thumb_v"], 2)

            # 3. 用户删除该自动收录项 → 变为轻量墓碑（清空大字段）
            deleted = await db_shelf.delete_shelf_item(item_id, now_utc=now)
            self.assertTrue(deleted)
            self.assertIsNotNone(fake_pool.rows[item_id]["deleted_at"])
            self.assertEqual(fake_pool.rows[item_id]["media_url"], "")
            self.assertIsNone(fake_pool.rows[item_id]["payload_json"])

            # 4. 刷新历史消息再次触发自动收录 → 被墓碑拦截，绝不复活
            r3 = await db_shelf.collect_shelf_item(
                item_type="image",
                title="雪夜橘猫",
                media_url="/api/media/gen/20261229/cat.png",
                render_kind="ai-image",
                now_utc=now,
            )
            self.assertEqual(r3["status"], "dismissed")
            self.assertFalse(r3["collected"])
            self.assertIsNone(r3["item"])
            self.assertEqual(len(fake_pool.rows), 1)

            # 5. 批量历史补录保留原始 created_at 且跳过已删除墓碑
            orig_ms = 1766900000000
            batch_res = await db_shelf.collect_shelf_items_batch(
                [
                    {
                        "item_type": "image",
                        "title": "雪夜橘猫",
                        "media_url": "/api/media/gen/20261229/cat.png",
                        "created_at": orig_ms,
                    },
                    {
                        "item_type": "drawing",
                        "render_kind": "pencil-penwash",
                        "title": "旧日的玻璃花瓶",
                        "content": "Penwash.draw();",
                        "created_at": orig_ms,
                    },
                ],
                now_utc=now,
            )
            self.assertEqual(batch_res["created"], 1)
            self.assertEqual(batch_res["dismissed"], 1)
            new_row = [r for r in fake_pool.rows.values() if r["deleted_at"] is None][0]
            self.assertEqual(new_row["created_at"], datetime.fromtimestamp(orig_ms / 1000.0, tz=timezone.utc))


if __name__ == "__main__":
    unittest.main()
