"""Diary / Letter / Future Showcase Shelf persistence layer."""

from __future__ import annotations

import hashlib
import json
import re
import secrets
from datetime import datetime, timedelta, timezone as dt_timezone

import shared
from db import core as db_core

MAX_TITLE_CHARS = 120
MAX_CONTENT_CHARS = 120000
MAX_MOOD_CHARS = 32
MAX_HINT_CHARS = 240
MAX_PASSCODE_CHARS = 64
MAX_DEDUPE_KEY_CHARS = 160
MAX_THUMB_DATA_URL_CHARS = 95000

VALID_ITEM_TYPES = ("diary", "letter", "image", "widget", "journal", "chibi", "drawing")
BOOK_ITEM_TYPES = ("diary", "letter")
GALLERY_ITEM_TYPES = ("image", "journal", "chibi", "drawing")
COLLECTIBLE_ITEM_TYPES = ("image", "widget", "journal", "chibi", "drawing")
VALID_VISIBILITIES = ("public", "private")
VALID_UNLOCK_MODES = ("none", "time", "password", "both")
VALID_SOURCES = ("heartbeat", "chat", "manual")

_PASSCODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
_BEIJING_TZ = dt_timezone(timedelta(hours=8))

_table_ready = False


def reset_table_ready_cache():
    """测试专用：重置建表检查缓存。"""
    global _table_ready
    _table_ready = False


def _now_utc(now_utc: datetime | None = None) -> datetime:
    if now_utc is None:
        return datetime.now(dt_timezone.utc)
    if now_utc.tzinfo is None:
        return now_utc.replace(tzinfo=dt_timezone.utc)
    return now_utc.astimezone(dt_timezone.utc)


def generate_random_passcode(length: int = 6) -> str:
    """生成易读的随机短暗号（避开 0/O/1/I/L 易混淆字符）。"""
    n = max(4, min(16, int(length or 6)))
    return "".join(secrets.choice(_PASSCODE_ALPHABET) for _ in range(n))


def normalize_passcode_for_compare(raw: str | None) -> str:
    """规范化用户输入与存库暗号：去除空白、统一全角空格并忽略英文大小写。"""
    text = str(raw or "").replace("\u3000", " ").strip()
    text = re.sub(r"\s+", "", text)
    return text.lower()


def _normalize_item_type(raw: str | None) -> str:
    val = str(raw or "diary").strip().lower() or "diary"
    if val in ("mail", "note"):
        val = "letter"
    if val not in VALID_ITEM_TYPES:
        val = "diary"
    return val


def _normalize_visibility(raw: str | None) -> str:
    val = str(raw or "public").strip().lower() or "public"
    if val in ("secret", "locked", "encrypted"):
        val = "private"
    elif val in ("instant", "open", "normal"):
        val = "public"
    if val not in VALID_VISIBILITIES:
        val = "public"
    return val


def _normalize_unlock_mode(raw: str | None) -> str:
    val = str(raw or "none").strip().lower() or "none"
    if val in ("passcode", "code", "pwd", "key"):
        val = "password"
    elif val in ("timer", "schedule", "scheduled", "timed"):
        val = "time"
    elif val in ("dual", "time_or_password", "password_or_time"):
        val = "both"
    if val not in VALID_UNLOCK_MODES:
        val = "none"
    return val


def _normalize_source(raw: str | None) -> str:
    val = str(raw or "heartbeat").strip().lower() or "heartbeat"
    if val not in VALID_SOURCES:
        val = "heartbeat"
    return val


def build_dedupe_key(
    *,
    item_type: str = "",
    render_kind: str = "",
    media_url: str = "",
    content: str = "",
    explicit_key: str = "",
) -> str:
    """生成稳定的防重指纹，确保同一作品刷新/重登绝不重复收录，删后也不复活。"""
    raw_explicit = re.sub(r"\s+", "", str(explicit_key or "").strip())
    if raw_explicit:
        return raw_explicit[:MAX_DEDUPE_KEY_CHARS]

    clean_type = _normalize_item_type(item_type)
    clean_kind = str(render_kind or "").strip().lower()[:32]
    clean_url = str(media_url or "").strip()
    if clean_type == "image" and clean_url:
        # 去掉查询串与锚点，保留规范化站内路径
        base_url = clean_url.split("?", 1)[0].split("#", 1)[0]
        if len(base_url) <= MAX_DEDUPE_KEY_CHARS - 4:
            return f"img:{base_url}"
        digest = hashlib.sha256(base_url.encode("utf-8")).hexdigest()[:32]
        return f"img:sha256:{digest}"

    norm_content = re.sub(r"\r\n?", "\n", str(content or "")).strip()
    digest = hashlib.sha256(f"{clean_type}|{clean_kind}|{norm_content}".encode("utf-8")).hexdigest()[:32]
    prefix = "widget" if clean_type == "widget" else "art"
    kind_seg = clean_kind or clean_type
    return f"{prefix}:{kind_seg}:{digest}"[:MAX_DEDUPE_KEY_CHARS]


def _sanitize_collect_payload(payload: dict | None) -> dict | None:
    if not isinstance(payload, dict):
        return None
    cleaned: dict = {}
    for key in ("prompt", "aspect_ratio", "brush_label", "state_key", "message_id", "source_label"):
        val = payload.get(key)
        if val is None:
            continue
        s = str(val).strip()
        if not s:
            continue
        cleaned[key] = s[:4000] if key == "prompt" else s[:180]

    thumb = payload.get("thumb_data_url")
    if isinstance(thumb, str):
        thumb_clean = thumb.strip()
        if thumb_clean.startswith("data:image/") and len(thumb_clean) <= MAX_THUMB_DATA_URL_CHARS:
            cleaned["thumb_data_url"] = thumb_clean

    for num_key in ("width", "height", "thumb_v"):
        val = payload.get(num_key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0:
            cleaned[num_key] = int(val)

    return cleaned or None


def parse_unlock_at(
    unlock_at=None,
    *,
    unlock_after_hours=None,
    unlock_after_minutes=None,
    now_utc: datetime | None = None,
) -> datetime | None:
    """解析解锁时间：支持 ISO8601 字符串（无时区默认按北京时间 UTC+8）、datetime 或相对小时/分钟。"""
    base = _now_utc(now_utc)

    if isinstance(unlock_at, datetime):
        dt = unlock_at
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=_BEIJING_TZ)
        return dt.astimezone(dt_timezone.utc)

    if isinstance(unlock_at, str) and unlock_at.strip():
        raw = unlock_at.strip()
        # 兼容常见相对简写，如 "+12h" / "24h" / "30m" / "2d"
        rel_match = re.match(r"^\+?(\d+(?:\.\d+)?)\s*([mhd])$", raw, re.IGNORECASE)
        if rel_match:
            amount = float(rel_match.group(1))
            unit = rel_match.group(2).lower()
            mins = amount if unit == "m" else (amount * 60.0 if unit == "h" else amount * 1440.0)
            clamped_mins = max(1.0, min(365.0 * 1440.0, mins))
            return base + timedelta(minutes=clamped_mins)

        iso_candidate = raw.replace(" ", "T")
        if iso_candidate.endswith("Z"):
            iso_candidate = iso_candidate[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(iso_candidate)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=_BEIJING_TZ)
            return dt.astimezone(dt_timezone.utc)
        except ValueError:
            pass

    total_minutes = 0.0
    if unlock_after_hours is not None and unlock_after_hours != "":
        try:
            total_minutes += float(unlock_after_hours) * 60.0
        except (TypeError, ValueError):
            pass
    if unlock_after_minutes is not None and unlock_after_minutes != "":
        try:
            total_minutes += float(unlock_after_minutes)
        except (TypeError, ValueError):
            pass
    if total_minutes > 0:
        clamped_mins = max(1.0, min(365.0 * 1440.0, total_minutes))
        return base + timedelta(minutes=clamped_mins)

    return None


def _make_preview(content: str, max_chars: int = 120) -> str:
    cleaned = re.sub(r"\s+", " ", str(content or "")).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[:max_chars].rstrip() + "…"


def _to_iso(dt) -> str | None:
    if dt is None:
        return None
    if isinstance(dt, datetime):
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=dt_timezone.utc)
        return dt.astimezone(dt_timezone.utc).isoformat()
    return str(dt)


def _serialize_shelf_item(
    row,
    *,
    now_utc: datetime | None = None,
    include_secret: bool = False,
) -> dict:
    now = _now_utc(now_utc)
    visibility = str(row["visibility"] or "public")
    unlock_mode = str(row["unlock_mode"] or "none")
    unlock_at = row["unlock_at"]
    if isinstance(unlock_at, datetime) and unlock_at.tzinfo is None:
        unlock_at = unlock_at.replace(tzinfo=dt_timezone.utc)

    time_due = bool(
        unlock_mode in ("time", "both")
        and isinstance(unlock_at, datetime)
        and now >= unlock_at.astimezone(dt_timezone.utc)
    )
    effective_unlocked = bool(visibility == "public" or row["is_unlocked"] or time_due)

    remaining_seconds = None
    if not effective_unlocked and unlock_mode in ("time", "both") and isinstance(unlock_at, datetime):
        remaining_seconds = max(0, int((unlock_at.astimezone(dt_timezone.utc) - now).total_seconds()))
    elif effective_unlocked:
        remaining_seconds = 0

    raw_content = str(row["content"] or "")
    raw_payload = row["payload_json"]
    if isinstance(raw_payload, str):
        try:
            raw_payload = json.loads(raw_payload)
        except (ValueError, TypeError):
            raw_payload = None

    can_unlock_by_password = bool(not effective_unlocked and unlock_mode in ("password", "both"))
    can_unlock_by_time = bool(not effective_unlocked and unlock_mode in ("time", "both") and unlock_at is not None)

    item = {
        "id": int(row["id"]),
        "item_type": str(row["item_type"] or "diary"),
        "source": str(row["source"] or "heartbeat"),
        "session_id": str(row["session_id"] or ""),
        "title": str(row["title"] or ""),
        "mood": str(row["mood"] or ""),
        "visibility": visibility,
        "unlock_mode": unlock_mode,
        "unlock_at": _to_iso(unlock_at),
        "passcode_hint": str(row["passcode_hint"] or ""),
        "is_unlocked": effective_unlocked,
        "locked": not effective_unlocked,
        "unlocked_at": _to_iso(row["unlocked_at"]),
        "unlock_method": str(row["unlock_method"] or ("time" if (time_due and not row["is_unlocked"]) else "")),
        "can_unlock_by_password": can_unlock_by_password,
        "can_unlock_by_time": can_unlock_by_time,
        "remaining_seconds": remaining_seconds,
        "is_read": bool(row["is_read"]),
        "is_pinned": bool(row["is_pinned"]),
        "media_url": str(row["media_url"] or "") if (effective_unlocked or include_secret) else "",
        "render_kind": str(row["render_kind"] or ""),
        "payload": raw_payload if (effective_unlocked or include_secret) else None,
        "dedupe_key": str(row["dedupe_key"] or "") if ("dedupe_key" in row) else "",
        "content": raw_content if (effective_unlocked or include_secret) else "",
        "preview": _make_preview(raw_content) if (effective_unlocked or include_secret) else "",
        "created_at": _to_iso(row["created_at"]),
        "updated_at": _to_iso(row["updated_at"]),
    }

    if include_secret:
        item["passcode"] = str(row["passcode_plain"] or "")

    return item


async def ensure_shelf_table():
    global _table_ready
    if _table_ready:
        return
    if not shared.DATABASE_ENABLED:
        return
    pool = await db_core.get_pool()
    async with pool.acquire() as conn:
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS shelf_items (
                id              SERIAL PRIMARY KEY,
                item_type       TEXT NOT NULL DEFAULT 'diary',
                source          TEXT NOT NULL DEFAULT 'heartbeat',
                session_id      TEXT NOT NULL DEFAULT '',
                title           TEXT NOT NULL,
                content         TEXT NOT NULL DEFAULT '',
                mood            TEXT NOT NULL DEFAULT '',
                visibility      TEXT NOT NULL DEFAULT 'public',
                unlock_mode     TEXT NOT NULL DEFAULT 'none',
                unlock_at       TIMESTAMPTZ DEFAULT NULL,
                passcode_plain  TEXT NOT NULL DEFAULT '',
                passcode_hint   TEXT NOT NULL DEFAULT '',
                is_unlocked     BOOLEAN NOT NULL DEFAULT TRUE,
                unlocked_at     TIMESTAMPTZ DEFAULT NULL,
                unlock_method   TEXT NOT NULL DEFAULT '',
                is_read         BOOLEAN NOT NULL DEFAULT FALSE,
                is_pinned       BOOLEAN NOT NULL DEFAULT FALSE,
                media_url       TEXT NOT NULL DEFAULT '',
                render_kind     TEXT NOT NULL DEFAULT '',
                payload_json    JSONB DEFAULT NULL,
                dedupe_key      TEXT NOT NULL DEFAULT '',
                deleted_at      TIMESTAMPTZ DEFAULT NULL,
                created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
            );
        """)
        await conn.execute("""
            ALTER TABLE shelf_items
            ADD COLUMN IF NOT EXISTS dedupe_key TEXT NOT NULL DEFAULT '';
        """)
        await conn.execute("""
            ALTER TABLE shelf_items
            ADD COLUMN IF NOT EXISTS deleted_at TIMESTAMPTZ DEFAULT NULL;
        """)
        await conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_shelf_items_created
            ON shelf_items (is_pinned DESC, created_at DESC, id DESC);
        """)
        await conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_shelf_items_active_created
            ON shelf_items (is_pinned DESC, created_at DESC, id DESC)
            WHERE deleted_at IS NULL;
        """)
        await conn.execute("""
            CREATE UNIQUE INDEX IF NOT EXISTS idx_shelf_items_dedupe_key
            ON shelf_items (dedupe_key)
            WHERE dedupe_key <> '';
        """)
        await conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_shelf_items_type_vis
            ON shelf_items (item_type, visibility, is_unlocked, created_at DESC);
        """)
        await conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_shelf_items_unlock_due
            ON shelf_items (unlock_at)
            WHERE is_unlocked = FALSE AND unlock_at IS NOT NULL;
        """)
    _table_ready = True


async def _auto_unlock_due_items(conn, now_utc: datetime) -> int:
    """将已到达解锁时间的私密条目自动落库标记为已解锁。"""
    result = await conn.execute(
        """
        UPDATE shelf_items
        SET is_unlocked = TRUE,
            unlocked_at = COALESCE(unlocked_at, $1),
            unlock_method = CASE WHEN unlock_method = '' THEN 'time' ELSE unlock_method END,
            updated_at = $1
        WHERE deleted_at IS NULL
          AND is_unlocked = FALSE
          AND unlock_mode IN ('time', 'both')
          AND unlock_at IS NOT NULL
          AND unlock_at <= $1
        """,
        now_utc,
    )
    try:
        return int(str(result).split()[-1])
    except (ValueError, IndexError):
        return 0


async def create_shelf_item(
    *,
    item_type: str = "diary",
    title: str = "",
    content: str = "",
    mood: str = "",
    visibility: str = "public",
    unlock_mode: str = "none",
    unlock_at=None,
    unlock_after_hours=None,
    unlock_after_minutes=None,
    passcode: str = "",
    passcode_hint: str = "",
    source: str = "heartbeat",
    session_id: str = "",
    media_url: str = "",
    render_kind: str = "",
    payload: dict | None = None,
    now_utc: datetime | None = None,
) -> dict:
    """创建一条展示架日记/信件/作品记录，返回带内部元信息的结果（safe_item + passcode）。"""
    await ensure_shelf_table()
    now = _now_utc(now_utc)

    norm_type = _normalize_item_type(item_type)
    norm_source = _normalize_source(source)
    norm_title = str(title or "").strip()[:MAX_TITLE_CHARS]
    if not norm_title:
        norm_title = "写给阿狸的一封信" if norm_type == "letter" else "今日小记"

    norm_content = str(content or "").strip()
    if not norm_content and not str(media_url or "").strip():
        raise ValueError("正文内容不能为空")
    if len(norm_content) > MAX_CONTENT_CHARS:
        norm_content = norm_content[:MAX_CONTENT_CHARS].rstrip() + "\n\n（内容超出上限，已截断）"

    norm_mood = str(mood or "").strip()[:MAX_MOOD_CHARS]
    norm_vis = _normalize_visibility(visibility)
    norm_mode = _normalize_unlock_mode(unlock_mode)
    norm_hint = str(passcode_hint or "").strip()[:MAX_HINT_CHARS]
    norm_passcode = str(passcode or "").strip()[:MAX_PASSCODE_CHARS]
    parsed_unlock_at = parse_unlock_at(
        unlock_at,
        unlock_after_hours=unlock_after_hours,
        unlock_after_minutes=unlock_after_minutes,
        now_utc=now,
    )

    if norm_vis == "private":
        if norm_mode == "none":
            if parsed_unlock_at and norm_passcode:
                norm_mode = "both"
            elif parsed_unlock_at:
                norm_mode = "time"
            else:
                norm_mode = "password"

        if norm_mode in ("password", "both") and not norm_passcode:
            norm_passcode = generate_random_passcode(6)
        if norm_mode in ("time", "both") and parsed_unlock_at is None:
            parsed_unlock_at = now + timedelta(hours=24)
        if norm_mode == "time":
            norm_passcode = ""

        # 若指定的解锁时间已早于当前时间，至少推迟 5 分钟防止秒开（显式测试可传极短时间）
        if norm_mode in ("time", "both") and parsed_unlock_at is not None and parsed_unlock_at <= now:
            parsed_unlock_at = now + timedelta(minutes=5)

        is_unlocked = False
        unlocked_at = None
        unlock_method = ""
    else:
        norm_mode = "none"
        parsed_unlock_at = None
        norm_passcode = ""
        is_unlocked = True
        unlocked_at = now
        unlock_method = "public"

    payload_str = json.dumps(payload, ensure_ascii=False) if isinstance(payload, dict) else None

    pool = await db_core.get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            INSERT INTO shelf_items (
                item_type, source, session_id, title, content, mood,
                visibility, unlock_mode, unlock_at, passcode_plain, passcode_hint,
                is_unlocked, unlocked_at, unlock_method, is_read, is_pinned,
                media_url, render_kind, payload_json, created_at, updated_at
            )
            VALUES (
                $1, $2, $3, $4, $5, $6,
                $7, $8, $9, $10, $11,
                $12, $13, $14, FALSE, FALSE,
                $15, $16, $17::jsonb, $18, $18
            )
            RETURNING *
            """,
            norm_type,
            norm_source,
            str(session_id or "").strip(),
            norm_title,
            norm_content,
            norm_mood,
            norm_vis,
            norm_mode,
            parsed_unlock_at,
            norm_passcode,
            norm_hint,
            is_unlocked,
            unlocked_at,
            unlock_method,
            str(media_url or "").strip(),
            str(render_kind or "").strip(),
            payload_str,
            now,
        )

    safe_item = _serialize_shelf_item(row, now_utc=now, include_secret=False)
    return {
        "item": safe_item,
        "passcode": norm_passcode,
    }


def _parse_optional_created_at(raw, fallback: datetime) -> datetime:
    if raw is None or raw == "":
        return fallback
    if isinstance(raw, datetime):
        dt = raw
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=dt_timezone.utc)
        return dt.astimezone(dt_timezone.utc)
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        ts = float(raw)
        if ts > 1e12:
            ts = ts / 1000.0
        if ts > 0:
            try:
                return datetime.fromtimestamp(ts, tz=dt_timezone.utc)
            except (OverflowError, OSError, ValueError):
                return fallback
    if isinstance(raw, str):
        s = raw.strip()
        if s.isdigit():
            return _parse_optional_created_at(int(s), fallback)
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(s.replace(" ", "T"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=dt_timezone.utc)
            return dt.astimezone(dt_timezone.utc)
        except ValueError:
            return fallback
    return fallback


async def collect_shelf_item(
    *,
    item_type: str = "image",
    title: str = "",
    content: str = "",
    media_url: str = "",
    render_kind: str = "",
    payload: dict | None = None,
    source: str = "chat",
    session_id: str = "",
    dedupe_key: str = "",
    force_restore: bool = False,
    created_at=None,
    now_utc: datetime | None = None,
) -> dict:
    """自动/手动收录图片、代码画作或互动应用卡片到展示架（硬防重 + 软删除墓碑防复活）。"""
    await ensure_shelf_table()
    now = _now_utc(now_utc)
    item_created_at = _parse_optional_created_at(created_at, now)

    norm_type = _normalize_item_type(item_type)
    if norm_type not in COLLECTIBLE_ITEM_TYPES:
        raise ValueError(f"不支持自动收录的类型: {norm_type}")

    norm_kind = str(render_kind or "").strip().lower()[:32]
    norm_media = str(media_url or "").strip()[:1000]
    norm_content = str(content or "").strip()
    if len(norm_content) > MAX_CONTENT_CHARS:
        norm_content = norm_content[:MAX_CONTENT_CHARS].rstrip()

    if norm_type == "image" and not norm_media:
        raise ValueError("图片作品缺少 media_url")
    if norm_type != "image" and not norm_content:
        raise ValueError("画作或互动卡片缺少源码内容")

    default_titles = {
        "image": "灵感画作",
        "journal": "水彩手帐页",
        "chibi": "小动物拍立得",
        "drawing": "手绘小画",
        "widget": "互动小卡片",
    }
    norm_title = str(title or "").strip()[:MAX_TITLE_CHARS] or default_titles.get(norm_type, "展示架收藏")
    norm_source = _normalize_source(source)
    clean_payload = _sanitize_collect_payload(payload)
    norm_dedupe_key = build_dedupe_key(
        item_type=norm_type,
        render_kind=norm_kind,
        media_url=norm_media,
        content=norm_content,
        explicit_key=dedupe_key,
    )

    pool = await db_core.get_pool()
    async with pool.acquire() as conn:
        existing = await conn.fetchrow(
            "SELECT * FROM shelf_items WHERE dedupe_key = $1 LIMIT 1",
            norm_dedupe_key,
        )
        if existing:
            if existing["deleted_at"] is not None:
                if not force_restore:
                    return {"status": "dismissed", "collected": False, "item": None}
                payload_str = json.dumps(clean_payload, ensure_ascii=False) if clean_payload else None
                restored = await conn.fetchrow(
                    """
                    UPDATE shelf_items
                    SET deleted_at = NULL,
                        item_type = $2,
                        source = $3,
                        session_id = $4,
                        title = $5,
                        content = $6,
                        media_url = $7,
                        render_kind = $8,
                        payload_json = $9::jsonb,
                        is_unlocked = TRUE,
                        is_read = TRUE,
                        updated_at = $10
                    WHERE id = $1
                    RETURNING *
                    """,
                    int(existing["id"]),
                    norm_type,
                    norm_source,
                    str(session_id or "").strip(),
                    norm_title,
                    norm_content,
                    norm_media,
                    norm_kind,
                    payload_str,
                    now,
                )
                return {
                    "status": "restored",
                    "collected": True,
                    "item": _serialize_shelf_item(restored, now_utc=now, include_secret=False),
                }

            # 已存在且未删除：若新请求带了留念缩略图/提示词而库里还没有，静默补全
            merged_payload = existing["payload_json"]
            if isinstance(merged_payload, str):
                try:
                    merged_payload = json.loads(merged_payload)
                except (ValueError, TypeError):
                    merged_payload = {}
            if not isinstance(merged_payload, dict):
                merged_payload = {}

            need_patch = False
            if clean_payload:
                incoming_tv = int(clean_payload.get("thumb_v") or 0)
                existing_tv = int(merged_payload.get("thumb_v") or 0)
                if incoming_tv > existing_tv and clean_payload.get("thumb_data_url"):
                    merged_payload["thumb_data_url"] = clean_payload["thumb_data_url"]
                    merged_payload["thumb_v"] = incoming_tv
                    need_patch = True
                for k, v in clean_payload.items():
                    if k in ("thumb_data_url", "thumb_v"):
                        if v and not merged_payload.get(k):
                            merged_payload[k] = v
                            need_patch = True
                        continue
                    if v and not merged_payload.get(k):
                        merged_payload[k] = v
                        need_patch = True

            next_content = str(existing["content"] or "")
            if not next_content and norm_content:
                next_content = norm_content
                need_patch = True

            if need_patch:
                updated = await conn.fetchrow(
                    """
                    UPDATE shelf_items
                    SET content = $2,
                        payload_json = $3::jsonb,
                        updated_at = $4
                    WHERE id = $1
                    RETURNING *
                    """,
                    int(existing["id"]),
                    next_content,
                    json.dumps(merged_payload, ensure_ascii=False),
                    now,
                )
                return {
                    "status": "exists",
                    "collected": False,
                    "item": _serialize_shelf_item(updated, now_utc=now, include_secret=False),
                }

            return {
                "status": "exists",
                "collected": False,
                "item": _serialize_shelf_item(existing, now_utc=now, include_secret=False),
            }

        payload_str = json.dumps(clean_payload, ensure_ascii=False) if clean_payload else None
        row = await conn.fetchrow(
            """
            INSERT INTO shelf_items (
                item_type, source, session_id, title, content, mood,
                visibility, unlock_mode, unlock_at, passcode_plain, passcode_hint,
                is_unlocked, unlocked_at, unlock_method, is_read, is_pinned,
                media_url, render_kind, payload_json, dedupe_key, deleted_at,
                created_at, updated_at
            )
            VALUES (
                $1, $2, $3, $4, $5, '',
                'public', 'none', NULL, '', '',
                TRUE, $11, 'public', TRUE, FALSE,
                $7, $8, $9::jsonb, $10, NULL,
                $11, $6
            )
            ON CONFLICT (dedupe_key) WHERE dedupe_key <> '' DO NOTHING
            RETURNING *
            """,
            norm_type,
            norm_source,
            str(session_id or "").strip(),
            norm_title,
            norm_content,
            now,
            norm_media,
            norm_kind,
            payload_str,
            norm_dedupe_key,
            item_created_at,
        )
        if not row:
            # 并发冲突兜底：回查已有记录
            raced = await conn.fetchrow(
                "SELECT * FROM shelf_items WHERE dedupe_key = $1 LIMIT 1",
                norm_dedupe_key,
            )
            if not raced or raced["deleted_at"] is not None:
                return {"status": "dismissed", "collected": False, "item": None}
            return {
                "status": "exists",
                "collected": False,
                "item": _serialize_shelf_item(raced, now_utc=now, include_secret=False),
            }

    return {
        "status": "created",
        "collected": True,
        "item": _serialize_shelf_item(row, now_utc=now, include_secret=False),
    }


async def collect_shelf_items_batch(
    items: list[dict],
    *,
    now_utc: datetime | None = None,
) -> dict:
    """批量补录历史作品（单批最多 100 条，逐条走统一防重与软删除墓碑逻辑）。"""
    await ensure_shelf_table()
    now = _now_utc(now_utc)
    created = 0
    exists = 0
    dismissed = 0
    skipped = 0
    for raw in (items or [])[:100]:
        if not isinstance(raw, dict):
            skipped += 1
            continue
        try:
            res = await collect_shelf_item(
                item_type=raw.get("item_type") or raw.get("kind") or "image",
                title=raw.get("title") or "",
                content=raw.get("content") or "",
                media_url=raw.get("media_url") or "",
                render_kind=raw.get("render_kind") or "",
                payload=raw.get("payload") if isinstance(raw.get("payload"), dict) else None,
                source=raw.get("source") or "chat",
                session_id=raw.get("session_id") or "",
                dedupe_key=raw.get("dedupe_key") or "",
                force_restore=False,
                created_at=raw.get("created_at"),
                now_utc=now,
            )
            st = res.get("status")
            if st in ("created", "restored"):
                created += 1
            elif st == "exists":
                exists += 1
            elif st == "dismissed":
                dismissed += 1
            else:
                skipped += 1
        except ValueError:
            skipped += 1
    return {
        "created": created,
        "exists": exists,
        "dismissed": dismissed,
        "skipped": skipped,
        "total": created + exists + dismissed + skipped,
    }


async def list_shelf_items(
    *,
    category: str = "all",
    limit: int = 80,
    offset: int = 0,
    now_utc: datetime | None = None,
) -> dict:
    await ensure_shelf_table()
    now = _now_utc(now_utc)
    cat = str(category or "all").strip().lower() or "all"
    lim = max(1, min(120, int(limit or 80)))
    off = max(0, int(offset or 0))

    pool = await db_core.get_pool()
    async with pool.acquire() as conn:
        await _auto_unlock_due_items(conn, now)

        where_clause = "deleted_at IS NULL"
        params: list = []
        if cat in ("books", "bookcase"):
            where_clause = "deleted_at IS NULL AND item_type IN ('diary', 'letter')"
        elif cat in ("gallery", "media"):
            where_clause = "deleted_at IS NULL AND item_type IN ('image', 'journal', 'chibi', 'drawing')"
        elif cat in ("apps", "widgets"):
            where_clause = "deleted_at IS NULL AND item_type = 'widget'"
        elif cat == "diary":
            where_clause = "deleted_at IS NULL AND item_type = 'diary'"
        elif cat == "letter":
            where_clause = "deleted_at IS NULL AND item_type = 'letter'"
        elif cat == "private":
            where_clause = "deleted_at IS NULL AND visibility = 'private'"
        elif cat == "locked":
            where_clause = "deleted_at IS NULL AND is_unlocked = FALSE"
        elif cat == "pinned":
            where_clause = "deleted_at IS NULL AND is_pinned = TRUE"
        elif cat in VALID_ITEM_TYPES:
            where_clause = "deleted_at IS NULL AND item_type = $1"
            params.append(cat)

        rows = await conn.fetch(
            f"""
            SELECT * FROM shelf_items
            WHERE {where_clause}
            ORDER BY is_pinned DESC, created_at DESC, id DESC
            LIMIT ${len(params) + 1} OFFSET ${len(params) + 2}
            """,
            *params,
            lim,
            off,
        )

        counts_row = await conn.fetchrow(
            """
            SELECT
                COUNT(*)::int AS total_all,
                COUNT(*) FILTER (WHERE item_type IN ('diary', 'letter'))::int AS total_books,
                COUNT(*) FILTER (WHERE item_type IN ('image', 'journal', 'chibi', 'drawing'))::int AS total_gallery,
                COUNT(*) FILTER (WHERE item_type = 'widget')::int AS total_apps,
                COUNT(*) FILTER (WHERE item_type = 'diary')::int AS total_diary,
                COUNT(*) FILTER (WHERE item_type = 'letter')::int AS total_letter,
                COUNT(*) FILTER (WHERE visibility = 'private')::int AS total_private,
                COUNT(*) FILTER (WHERE is_unlocked = FALSE)::int AS locked_count,
                COUNT(*) FILTER (WHERE is_unlocked = TRUE AND is_read = FALSE)::int AS unread_count
            FROM shelf_items
            WHERE deleted_at IS NULL
            """
        )

    items = [_serialize_shelf_item(r, now_utc=now, include_secret=False) for r in rows]
    total_all = int(counts_row["total_all"] or 0) if counts_row else 0
    return {
        "items": items,
        "total": total_all,
        "unread_count": int(counts_row["unread_count"] or 0) if counts_row else 0,
        "locked_count": int(counts_row["locked_count"] or 0) if counts_row else 0,
        "counts": {
            "all": total_all,
            "books": int(counts_row["total_books"] or 0) if counts_row else 0,
            "gallery": int(counts_row["total_gallery"] or 0) if counts_row else 0,
            "apps": int(counts_row["total_apps"] or 0) if counts_row else 0,
            "diary": int(counts_row["total_diary"] or 0) if counts_row else 0,
            "letter": int(counts_row["total_letter"] or 0) if counts_row else 0,
            "private": int(counts_row["total_private"] or 0) if counts_row else 0,
        },
    }


async def get_shelf_item(item_id: int, *, now_utc: datetime | None = None) -> dict | None:
    await ensure_shelf_table()
    now = _now_utc(now_utc)
    pool = await db_core.get_pool()
    async with pool.acquire() as conn:
        await _auto_unlock_due_items(conn, now)
        row = await conn.fetchrow(
            "SELECT * FROM shelf_items WHERE id = $1 AND deleted_at IS NULL",
            int(item_id),
        )
    if not row:
        return None
    return _serialize_shelf_item(row, now_utc=now, include_secret=False)


async def unlock_shelf_item(
    item_id: int,
    passcode: str = "",
    *,
    now_utc: datetime | None = None,
) -> dict:
    """校验暗号或到点状态并解锁私密日记/信件。"""
    await ensure_shelf_table()
    now = _now_utc(now_utc)
    pool = await db_core.get_pool()
    async with pool.acquire() as conn:
        await _auto_unlock_due_items(conn, now)
        row = await conn.fetchrow(
            "SELECT * FROM shelf_items WHERE id = $1 AND deleted_at IS NULL",
            int(item_id),
        )
        if not row:
            raise LookupError("这条展示架记录不存在")

        if row["visibility"] == "public" or row["is_unlocked"]:
            return _serialize_shelf_item(row, now_utc=now, include_secret=False)

        unlock_mode = str(row["unlock_mode"] or "none")
        if unlock_mode not in ("password", "both"):
            raise PermissionError("这封信是按时间自动拆封的时光胶囊，还没到约定时间哦～")

        expected = normalize_passcode_for_compare(row["passcode_plain"])
        provided = normalize_passcode_for_compare(passcode)
        if not provided or not expected or provided != expected:
            raise PermissionError("暗号好像不太对，再看看封面小线索，或者去问问他吧～")

        updated = await conn.fetchrow(
            """
            UPDATE shelf_items
            SET is_unlocked = TRUE,
                unlocked_at = $2,
                unlock_method = 'password',
                updated_at = $2
            WHERE id = $1 AND deleted_at IS NULL
            RETURNING *
            """,
            int(item_id),
            now,
        )
    return _serialize_shelf_item(updated, now_utc=now, include_secret=False)


async def mark_shelf_item_read(item_id: int, *, now_utc: datetime | None = None) -> dict | None:
    await ensure_shelf_table()
    now = _now_utc(now_utc)
    pool = await db_core.get_pool()
    async with pool.acquire() as conn:
        await _auto_unlock_due_items(conn, now)
        row = await conn.fetchrow(
            """
            UPDATE shelf_items
            SET is_read = CASE WHEN is_unlocked THEN TRUE ELSE is_read END,
                updated_at = $2
            WHERE id = $1 AND deleted_at IS NULL
            RETURNING *
            """,
            int(item_id),
            now,
        )
    if not row:
        return None
    return _serialize_shelf_item(row, now_utc=now, include_secret=False)


async def update_shelf_item(
    item_id: int,
    *,
    is_pinned: bool | None = None,
    is_read: bool | None = None,
    now_utc: datetime | None = None,
) -> dict | None:
    await ensure_shelf_table()
    now = _now_utc(now_utc)
    sets = ["updated_at = $2"]
    params: list = [int(item_id), now]
    if is_pinned is not None:
        params.append(bool(is_pinned))
        sets.append(f"is_pinned = ${len(params)}")
    if is_read is not None:
        params.append(bool(is_read))
        sets.append(f"is_read = CASE WHEN is_unlocked THEN ${len(params)} ELSE is_read END")

    pool = await db_core.get_pool()
    async with pool.acquire() as conn:
        await _auto_unlock_due_items(conn, now)
        row = await conn.fetchrow(
            f"UPDATE shelf_items SET {', '.join(sets)} WHERE id = $1 AND deleted_at IS NULL RETURNING *",
            *params,
        )
    if not row:
        return None
    return _serialize_shelf_item(row, now_utc=now, include_secret=False)


async def delete_shelf_item(item_id: int, *, now_utc: datetime | None = None) -> bool:
    """删除展示架条目：带 dedupe_key 的自动收录项转为轻量防重墓碑，普通日记/信件直接删除。"""
    await ensure_shelf_table()
    now = _now_utc(now_utc)
    pool = await db_core.get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            "SELECT id, dedupe_key, deleted_at FROM shelf_items WHERE id = $1",
            int(item_id),
        )
        if not row or row["deleted_at"] is not None:
            return False
        if str(row["dedupe_key"] or "").strip():
            result = await conn.execute(
                """
                UPDATE shelf_items
                SET deleted_at = $2,
                    title = '',
                    content = '',
                    mood = '',
                    media_url = '',
                    payload_json = NULL,
                    is_pinned = FALSE,
                    is_read = TRUE,
                    updated_at = $2
                WHERE id = $1 AND deleted_at IS NULL
                """,
                int(item_id),
                now,
            )
            return str(result).endswith(" 1")
        result = await conn.execute("DELETE FROM shelf_items WHERE id = $1", int(item_id))
    return str(result).endswith(" 1")


async def count_unread_shelf_items(*, now_utc: datetime | None = None) -> int:
    await ensure_shelf_table()
    now = _now_utc(now_utc)
    pool = await db_core.get_pool()
    async with pool.acquire() as conn:
        await _auto_unlock_due_items(conn, now)
        row = await conn.fetchrow(
            """
            SELECT COUNT(*)::int AS cnt
            FROM shelf_items
            WHERE deleted_at IS NULL AND is_unlocked = TRUE AND is_read = FALSE
            """
        )
    return int(row["cnt"] or 0) if row else 0


async def count_today_heartbeat_diaries(*, now_utc: datetime | None = None) -> int:
    """统计北京时间今日通过自主唤醒写入的日记/信件数。"""
    await ensure_shelf_table()
    now = _now_utc(now_utc)
    local_now = now.astimezone(_BEIJING_TZ)
    day_start_local = local_now.replace(hour=0, minute=0, second=0, microsecond=0)
    day_start_utc = day_start_local.astimezone(dt_timezone.utc)
    pool = await db_core.get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            SELECT COUNT(*)::int AS cnt
            FROM shelf_items
            WHERE deleted_at IS NULL
              AND source = 'heartbeat'
              AND item_type IN ('diary', 'letter')
              AND created_at >= $1
            """,
            day_start_utc,
        )
    return int(row["cnt"] or 0) if row else 0


async def list_shelf_keys_for_ai(
    *,
    limit: int = 15,
    only_locked: bool = False,
    now_utc: datetime | None = None,
) -> list[dict]:
    """供模型按需查询自己放到展示架上的日记/信件状态与自拟暗号（不污染常驻系统提示）。"""
    await ensure_shelf_table()
    now = _now_utc(now_utc)
    lim = max(1, min(30, int(limit or 15)))
    pool = await db_core.get_pool()
    async with pool.acquire() as conn:
        await _auto_unlock_due_items(conn, now)
        where_sql = "deleted_at IS NULL AND is_unlocked = FALSE" if only_locked else "deleted_at IS NULL"
        rows = await conn.fetch(
            f"""
            SELECT * FROM shelf_items
            WHERE {where_sql}
            ORDER BY created_at DESC, id DESC
            LIMIT $1
            """,
            lim,
        )

    result = []
    for r in rows:
        item = _serialize_shelf_item(r, now_utc=now, include_secret=True)
        result.append(
            {
                "id": item["id"],
                "item_type": item["item_type"],
                "title": item["title"],
                "mood": item["mood"],
                "visibility": item["visibility"],
                "unlock_mode": item["unlock_mode"],
                "is_unlocked": item["is_unlocked"],
                "unlock_at": item["unlock_at"],
                "passcode": item.get("passcode", ""),
                "passcode_hint": item["passcode_hint"],
                "created_at": item["created_at"],
            }
        )
    return result
