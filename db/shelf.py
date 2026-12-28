"""Diary / Letter / Future Showcase Shelf persistence layer."""

from __future__ import annotations

import json
import re
import secrets
from datetime import datetime, timedelta, timezone as dt_timezone

import shared
from db import core as db_core

MAX_TITLE_CHARS = 120
MAX_CONTENT_CHARS = 40000
MAX_MOOD_CHARS = 32
MAX_HINT_CHARS = 240
MAX_PASSCODE_CHARS = 64

VALID_ITEM_TYPES = ("diary", "letter", "image", "widget", "journal", "chibi", "drawing")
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
                created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
            );
        """)
        await conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_shelf_items_created
            ON shelf_items (is_pinned DESC, created_at DESC, id DESC);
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
        WHERE is_unlocked = FALSE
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


async def list_shelf_items(
    *,
    category: str = "all",
    limit: int = 50,
    offset: int = 0,
    now_utc: datetime | None = None,
) -> dict:
    await ensure_shelf_table()
    now = _now_utc(now_utc)
    cat = str(category or "all").strip().lower() or "all"
    lim = max(1, min(100, int(limit or 50)))
    off = max(0, int(offset or 0))

    pool = await db_core.get_pool()
    async with pool.acquire() as conn:
        await _auto_unlock_due_items(conn, now)

        where_clause = "TRUE"
        params: list = []
        if cat == "diary":
            where_clause = "item_type = 'diary'"
        elif cat == "letter":
            where_clause = "item_type = 'letter'"
        elif cat == "private":
            where_clause = "visibility = 'private'"
        elif cat == "locked":
            where_clause = "is_unlocked = FALSE"
        elif cat == "pinned":
            where_clause = "is_pinned = TRUE"
        elif cat in VALID_ITEM_TYPES:
            where_clause = "item_type = $1"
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
                COUNT(*) FILTER (WHERE item_type = 'diary')::int AS total_diary,
                COUNT(*) FILTER (WHERE item_type = 'letter')::int AS total_letter,
                COUNT(*) FILTER (WHERE visibility = 'private')::int AS total_private,
                COUNT(*) FILTER (WHERE is_unlocked = FALSE)::int AS locked_count,
                COUNT(*) FILTER (WHERE is_unlocked = TRUE AND is_read = FALSE)::int AS unread_count
            FROM shelf_items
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
        row = await conn.fetchrow("SELECT * FROM shelf_items WHERE id = $1", int(item_id))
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
        row = await conn.fetchrow("SELECT * FROM shelf_items WHERE id = $1", int(item_id))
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
            WHERE id = $1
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
            WHERE id = $1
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
            f"UPDATE shelf_items SET {', '.join(sets)} WHERE id = $1 RETURNING *",
            *params,
        )
    if not row:
        return None
    return _serialize_shelf_item(row, now_utc=now, include_secret=False)


async def delete_shelf_item(item_id: int) -> bool:
    await ensure_shelf_table()
    pool = await db_core.get_pool()
    async with pool.acquire() as conn:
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
            WHERE is_unlocked = TRUE AND is_read = FALSE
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
            WHERE source = 'heartbeat'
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
        where_sql = "is_unlocked = FALSE" if only_locked else "TRUE"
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
