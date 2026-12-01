"""Cross-client MCP delivery inbox & double-layer chat handoff persistence."""

from __future__ import annotations

import hashlib
import json
from datetime import date, datetime, timezone as dt_timezone

import shared
from db import conversations as db_conversations
from db import core as db_core
from db import memories as db_memories

MAX_TITLE_CHARS = 120
MAX_BRIEF_CHARS = 1200
MAX_FULL_CONTENT_CHARS = 40000
MAX_TAGS = 8
MAX_TAG_CHARS = 32
DEDUPE_WINDOW_SECONDS = 60

VALID_DELIVERY_MODES = ("inbox", "chat")
VALID_DELIVERY_STATUSES = ("unread", "read", "applied", "archived")

_table_ready = False


def reset_table_ready_cache():
    """测试专用：重置建表检查缓存。"""
    global _table_ready
    _table_ready = False


def _normalize_title(raw: str | None) -> str:
    text = str(raw or "").strip()
    if not text:
        raise ValueError("title 不能为空")
    if len(text) > MAX_TITLE_CHARS:
        text = text[:MAX_TITLE_CHARS].rstrip()
    return text


def _normalize_brief(raw: str | None) -> str:
    text = str(raw or "").strip()
    if not text:
        raise ValueError("brief 不能为空")
    if len(text) > MAX_BRIEF_CHARS:
        text = text[:MAX_BRIEF_CHARS].rstrip() + "…"
    return text


def _normalize_full_content(raw: str | None, fallback_brief: str = "") -> str:
    text = str(raw or "").strip()
    if not text:
        text = fallback_brief
    if len(text) > MAX_FULL_CONTENT_CHARS:
        text = text[:MAX_FULL_CONTENT_CHARS].rstrip() + "\n\n（内容超出上限，已截断）"
    return text


def _normalize_tags(raw) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        items = [seg.strip() for seg in raw.replace("，", ",").split(",")]
    elif isinstance(raw, list):
        items = [str(item or "").strip() for item in raw]
    else:
        raise ValueError("tags 必须是字符串数组")
    cleaned: list[str] = []
    for item in items:
        if not item:
            continue
        item = item[:MAX_TAG_CHARS]
        if item not in cleaned:
            cleaned.append(item)
        if len(cleaned) >= MAX_TAGS:
            break
    return cleaned


def _normalize_source(raw: str | None) -> str:
    text = str(raw or "").strip() or "gemini_official"
    return text[:64]


def _normalize_mode(raw: str | None) -> str:
    mode = str(raw or "inbox").strip().lower() or "inbox"
    if mode not in VALID_DELIVERY_MODES:
        raise ValueError(f"mode 必须是 {' 或 '.join(VALID_DELIVERY_MODES)}")
    return mode


def _normalize_status(raw: str | None) -> str:
    status = str(raw or "").strip().lower()
    if status not in VALID_DELIVERY_STATUSES:
        raise ValueError(f"status 必须是 {', '.join(VALID_DELIVERY_STATUSES)} 之一")
    return status


def _compute_content_hash(title: str, brief: str, full_content: str, mode: str) -> str:
    payload = f"{mode}\n{title}\n{brief}\n{full_content}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _serialize_delivery(row) -> dict:
    item = dict(row)
    tags = item.get("tags")
    if isinstance(tags, str):
        try:
            tags = json.loads(tags)
        except (ValueError, TypeError):
            tags = []
    if not isinstance(tags, list):
        tags = []
    item["tags"] = [str(t) for t in tags if t is not None]
    for key in ("created_at", "updated_at"):
        val = item.get(key)
        if isinstance(val, (date, datetime)):
            item[key] = val.isoformat()
    item.pop("content_hash", None)
    return item


async def ensure_deliveries_table():
    """确保 mcp_deliveries 表与轻量索引存在（不建向量列、零后台模型负担）。"""
    global _table_ready
    if _table_ready:
        return
    pool = await db_core.get_pool()
    async with pool.acquire() as conn:
        await conn.execute(
            """CREATE TABLE IF NOT EXISTS mcp_deliveries (
                   id                  SERIAL PRIMARY KEY,
                   title               TEXT NOT NULL,
                   brief               TEXT NOT NULL,
                   full_content        TEXT NOT NULL DEFAULT '',
                   tags                JSONB NOT NULL DEFAULT '[]'::jsonb,
                   source              TEXT NOT NULL DEFAULT 'gemini_official',
                   mode                TEXT NOT NULL DEFAULT 'inbox',
                   status              TEXT NOT NULL DEFAULT 'unread',
                   content_hash        TEXT NOT NULL DEFAULT '',
                   target_session_id   TEXT DEFAULT NULL,
                   injected_message_id INTEGER DEFAULT NULL,
                   saved_memory_id     INTEGER DEFAULT NULL,
                   created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                   updated_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
               );"""
        )
        await conn.execute(
            """CREATE INDEX IF NOT EXISTS idx_mcp_deliveries_status_created
               ON mcp_deliveries (status, created_at DESC, id DESC);"""
        )
        await conn.execute(
            """CREATE INDEX IF NOT EXISTS idx_mcp_deliveries_hash_created
               ON mcp_deliveries (content_hash, created_at DESC);"""
        )
    _table_ready = True


async def resolve_delivery_target_session_id(explicit_session_id: str | None = None) -> str:
    """解析投递目标主会话：显式传入 > 当前活跃主会话 > 最近分区会话 > 最近对话 > default。"""
    sid = (explicit_session_id or "").strip()
    if sid:
        return sid
    active = shared.get_active_session_id()
    if active:
        return active
    try:
        threads = await db_conversations.list_all_session_cache_states()
        if threads:
            return threads[0]["session_id"]
    except Exception:
        pass
    try:
        recent_convs, _ = await db_conversations.get_conversations_paginated(page=1, per_page=1)
        if recent_convs:
            return recent_convs[0]["session_id"]
    except Exception:
        pass
    return "default"


async def create_delivery(
    *,
    title: str,
    brief: str,
    full_content: str = "",
    tags: list[str] | str | None = None,
    source: str = "gemini_official",
    mode: str = "inbox",
    target_session_id: str | None = None,
) -> dict:
    """写入跨端投递包裹，60 秒内相同内容哈希幂等防重。"""
    await ensure_deliveries_table()
    clean_title = _normalize_title(title)
    clean_brief = _normalize_brief(brief)
    clean_full = _normalize_full_content(full_content, fallback_brief=clean_brief)
    clean_tags = _normalize_tags(tags)
    clean_source = _normalize_source(source)
    clean_mode = _normalize_mode(mode)
    clean_sid = (target_session_id or "").strip() or None
    content_hash = _compute_content_hash(clean_title, clean_brief, clean_full, clean_mode)
    tags_json = json.dumps(clean_tags, ensure_ascii=False)

    pool = await db_core.get_pool()
    async with pool.acquire() as conn:
        existing = await conn.fetchrow(
            """SELECT * FROM mcp_deliveries
               WHERE content_hash = $1
                 AND created_at >= NOW() - ($2::double precision * INTERVAL '1 second')
               ORDER BY id DESC
               LIMIT 1""",
            content_hash,
            float(DEDUPE_WINDOW_SECONDS),
        )
        if existing:
            return {
                "status": "duplicate",
                "delivery": _serialize_delivery(existing),
            }

        row = await conn.fetchrow(
            """INSERT INTO mcp_deliveries (
                   title, brief, full_content, tags, source, mode, status,
                   content_hash, target_session_id
               ) VALUES (
                   $1, $2, $3, $4::jsonb, $5, $6, 'unread', $7, $8
               )
               RETURNING *""",
            clean_title,
            clean_brief,
            clean_full,
            tags_json,
            clean_source,
            clean_mode,
            content_hash,
            clean_sid,
        )
    return {
        "status": "created",
        "delivery": _serialize_delivery(row),
    }


async def count_unread_deliveries() -> int:
    await ensure_deliveries_table()
    pool = await db_core.get_pool()
    async with pool.acquire() as conn:
        val = await conn.fetchval(
            "SELECT COUNT(*) FROM mcp_deliveries WHERE status = 'unread'"
        )
    return int(val or 0)


async def list_deliveries(
    *,
    status: str = "active",
    limit: int = 30,
    offset: int = 0,
) -> dict:
    await ensure_deliveries_table()
    norm_status = (status or "active").strip().lower()
    if norm_status not in ("active", "all", *VALID_DELIVERY_STATUSES):
        raise ValueError("status 必须是 active、all、unread、read、applied 或 archived")
    lim = max(1, min(100, int(limit)))
    off = max(0, int(offset))

    pool = await db_core.get_pool()
    async with pool.acquire() as conn:
        if norm_status == "active":
            where = "WHERE status != 'archived'"
            params = [lim, off]
            count_params = []
        elif norm_status == "all":
            where = ""
            params = [lim, off]
            count_params = []
        else:
            where = "WHERE status = $1"
            params = [norm_status, lim, off]
            count_params = [norm_status]

        limit_idx = len(count_params) + 1
        offset_idx = len(count_params) + 2
        rows = await conn.fetch(
            f"""SELECT * FROM mcp_deliveries
                {where}
                ORDER BY created_at DESC, id DESC
                LIMIT ${limit_idx} OFFSET ${offset_idx}""",
            *params,
        )
        total = await conn.fetchval(
            f"SELECT COUNT(*) FROM mcp_deliveries {where}",
            *count_params,
        )
        unread_count = await conn.fetchval(
            "SELECT COUNT(*) FROM mcp_deliveries WHERE status = 'unread'"
        )

    return {
        "deliveries": [_serialize_delivery(r) for r in rows],
        "total": int(total or 0),
        "unread_count": int(unread_count or 0),
    }


async def get_delivery_by_id(delivery_id: int) -> dict | None:
    if isinstance(delivery_id, bool) or not isinstance(delivery_id, int) or delivery_id < 1:
        raise ValueError("delivery_id 必须是正整数")
    await ensure_deliveries_table()
    pool = await db_core.get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            "SELECT * FROM mcp_deliveries WHERE id = $1",
            delivery_id,
        )
    return _serialize_delivery(row) if row else None


async def update_delivery(
    delivery_id: int,
    *,
    title: str | None = None,
    brief: str | None = None,
    full_content: str | None = None,
    tags: list[str] | str | None = None,
    status: str | None = None,
    target_session_id: str | None = None,
    injected_message_id: int | None = None,
    saved_memory_id: int | None = None,
) -> dict | None:
    if isinstance(delivery_id, bool) or not isinstance(delivery_id, int) or delivery_id < 1:
        raise ValueError("delivery_id 必须是正整数")
    await ensure_deliveries_table()

    sets: list[str] = []
    params: list = []

    def _add(col: str, val, cast: str = ""):
        params.append(val)
        sets.append(f"{col} = ${len(params)}{cast}")

    if title is not None:
        _add("title", _normalize_title(title))
    if brief is not None:
        _add("brief", _normalize_brief(brief))
    if full_content is not None:
        _add("full_content", _normalize_full_content(full_content))
    if tags is not None:
        _add("tags", json.dumps(_normalize_tags(tags), ensure_ascii=False), "::jsonb")
    if status is not None:
        _add("status", _normalize_status(status))
    if target_session_id is not None:
        _add("target_session_id", (target_session_id or "").strip() or None)
    if injected_message_id is not None:
        _add("injected_message_id", int(injected_message_id))
    if saved_memory_id is not None:
        _add("saved_memory_id", int(saved_memory_id))

    if not sets:
        return await get_delivery_by_id(delivery_id)

    sets.append("updated_at = NOW()")
    params.append(delivery_id)
    id_idx = len(params)

    pool = await db_core.get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            f"""UPDATE mcp_deliveries
                SET {', '.join(sets)}
                WHERE id = ${id_idx}
                RETURNING *""",
            *params,
        )
    return _serialize_delivery(row) if row else None


async def delete_delivery(delivery_id: int) -> bool:
    if isinstance(delivery_id, bool) or not isinstance(delivery_id, int) or delivery_id < 1:
        raise ValueError("delivery_id 必须是正整数")
    await ensure_deliveries_table()
    pool = await db_core.get_pool()
    async with pool.acquire() as conn:
        result = await conn.execute(
            "DELETE FROM mcp_deliveries WHERE id = $1",
            delivery_id,
        )
    return bool(result and int(result.split()[-1]) > 0)


async def inject_delivery_to_session(
    delivery_id: int,
    *,
    session_id: str | None = None,
    title: str | None = None,
    brief: str | None = None,
    full_content: str | None = None,
) -> dict:
    """将投递包以双层瘦身胶囊（mcp_handoff）写入主会话：content 仅放 brief，full_content 仅放 proactive_meta。"""
    current = await get_delivery_by_id(delivery_id)
    if not current:
        raise LookupError("投递包裹不存在")

    if any(v is not None for v in (title, brief, full_content)):
        current = await update_delivery(
            delivery_id,
            title=title,
            brief=brief,
            full_content=full_content,
        )

    target_sid = await resolve_delivery_target_session_id(
        session_id or current.get("target_session_id")
    )
    proactive_meta = {
        "delivery_id": current["id"],
        "title": current["title"],
        "brief": current["brief"],
        "full_content": current["full_content"] or current["brief"],
        "source": current.get("source") or "gemini_official",
        "tags": current.get("tags") or [],
    }
    msg_id = await db_conversations.save_message(
        session_id=target_sid,
        role="assistant",
        content=current["brief"],
        model="mcp-handoff",
        message_type="mcp_handoff",
        proactive_meta=proactive_meta,
        skip_memory_extract=True,
        memory_extracted=True,
    )
    updated = await update_delivery(
        delivery_id,
        status="applied",
        target_session_id=target_sid,
        injected_message_id=msg_id,
    )
    created_at_iso = datetime.now(dt_timezone.utc).isoformat()
    message_payload = {
        "id": msg_id,
        "session_id": target_sid,
        "role": "assistant",
        "content": current["brief"],
        "reasoning": "",
        "usage": None,
        "timing": None,
        "model": "mcp-handoff",
        "message_type": "mcp_handoff",
        "proactive_meta": proactive_meta,
        "created_at": created_at_iso,
    }
    return {
        "delivery": updated,
        "message": message_payload,
    }


async def save_delivery_to_memory(
    delivery_id: int,
    *,
    importance: int = 5,
    title: str | None = None,
    brief: str | None = None,
) -> dict:
    """将投递包的精简 brief 转存为普通（非 pinned）Pawwake 记忆，平时 0 Token、聊到再按需召回。"""
    if not shared.MEMORY_ENABLED:
        raise RuntimeError("记忆系统未启用")
    if isinstance(importance, bool) or not isinstance(importance, int) or not 1 <= importance <= 10:
        raise ValueError("importance 必须是 1 到 10 的整数")

    current = await get_delivery_by_id(delivery_id)
    if not current:
        raise LookupError("投递包裹不存在")

    if any(v is not None for v in (title, brief)):
        current = await update_delivery(
            delivery_id,
            title=title,
            brief=brief,
        )

    external_id = f"mcp_delivery:{delivery_id}"
    memory_id = await db_memories.save_memory(
        content=current["brief"],
        importance=importance,
        source_session="mcp_delivery",
        title=current["title"],
        layer=1,
        external_id=external_id,
    )
    if memory_id is None:
        existing = await db_memories.get_memory_by_external_id(external_id)
        if existing:
            memory_id = existing["id"]
        else:
            raise RuntimeError("转存记忆失败")

    next_status = "applied" if current.get("status") == "unread" else None
    updated = await update_delivery(
        delivery_id,
        status=next_status,
        saved_memory_id=memory_id,
    )
    return {
        "delivery": updated,
        "memory_id": memory_id,
    }
