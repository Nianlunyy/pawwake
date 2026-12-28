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


if __name__ == "__main__":
    unittest.main()
