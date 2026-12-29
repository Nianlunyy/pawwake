"""Diary / Letter / Showcase Shelf API routes."""

from fastapi import APIRouter, Body, Query
from fastapi.responses import JSONResponse

import shared
from db import core as db_core
from db import shelf as db_shelf

router = APIRouter()


@router.get("/api/shelf")
async def api_list_shelf(
    category: str = Query(default="all"),
    limit: int = Query(default=80, ge=1, le=120),
    offset: int = Query(default=0, ge=0),
):
    try:
        data = await db_shelf.list_shelf_items(category=category, limit=limit, offset=offset)
        return {"status": "ok", **data}
    except ValueError as exc:
        return JSONResponse(status_code=400, content={"error": str(exc)})
    except Exception:
        return shared._api_failure("读取展示架失败", items=[], unread_count=0, locked_count=0)


@router.get("/api/shelf/summary")
async def api_shelf_summary():
    try:
        data = await db_shelf.list_shelf_items(category="all", limit=1, offset=0)
        today_hb_count = await db_shelf.count_today_heartbeat_diaries()
        return {
            "status": "ok",
            "total": data["total"],
            "unread_count": data["unread_count"],
            "locked_count": data["locked_count"],
            "counts": data["counts"],
            "diary_enabled": bool(getattr(shared, "HEARTBEAT_DIARY_ENABLED", True)),
            "diary_daily_limit": int(getattr(shared, "HEARTBEAT_DIARY_DAILY_LIMIT", 2)),
            "today_heartbeat_count": today_hb_count,
        }
    except Exception:
        return shared._api_failure("获取展示架摘要失败", unread_count=0, locked_count=0)


@router.get("/api/shelf/config")
async def api_get_shelf_config():
    try:
        today_hb_count = await db_shelf.count_today_heartbeat_diaries()
        return {
            "status": "ok",
            "diary_enabled": bool(getattr(shared, "HEARTBEAT_DIARY_ENABLED", True)),
            "diary_daily_limit": int(getattr(shared, "HEARTBEAT_DIARY_DAILY_LIMIT", 2)),
            "today_heartbeat_count": today_hb_count,
        }
    except Exception:
        return shared._api_failure("读取展示架配置失败")


@router.put("/api/shelf/config")
@router.post("/api/shelf/config")
async def api_update_shelf_config(body: dict = Body(default={})):
    try:
        if not isinstance(body, dict):
            return JSONResponse(status_code=400, content={"error": "请求体必须为 JSON 对象"})
        if "diary_enabled" in body:
            enabled = bool(body["diary_enabled"])
            shared.HEARTBEAT_DIARY_ENABLED = enabled
            await db_core.set_gateway_config("HEARTBEAT_DIARY_ENABLED", "true" if enabled else "false")
        if "diary_daily_limit" in body:
            raw_lim = body["diary_daily_limit"]
            if isinstance(raw_lim, bool):
                raise ValueError("diary_daily_limit 必须是整数")
            lim = max(0, min(10, int(raw_lim)))
            shared.HEARTBEAT_DIARY_DAILY_LIMIT = lim
            await db_core.set_gateway_config("HEARTBEAT_DIARY_DAILY_LIMIT", str(lim))
        today_hb_count = await db_shelf.count_today_heartbeat_diaries()
        return {
            "status": "ok",
            "diary_enabled": bool(shared.HEARTBEAT_DIARY_ENABLED),
            "diary_daily_limit": int(shared.HEARTBEAT_DIARY_DAILY_LIMIT),
            "today_heartbeat_count": today_hb_count,
        }
    except (ValueError, TypeError) as exc:
        return JSONResponse(status_code=400, content={"error": str(exc)})
    except Exception:
        return shared._api_failure("保存展示架配置失败")


@router.post("/api/shelf/ai-write")
async def api_ai_write_shelf(body: dict = Body(default={})):
    """供模型工具（平时聊天或自主唤醒）写入一篇日记或信件到展示架。"""
    try:
        if not isinstance(body, dict):
            return JSONResponse(status_code=400, content={"error": "请求体必须为 JSON 对象"})
        if not getattr(shared, "HEARTBEAT_DIARY_ENABLED", True):
            return JSONResponse(
                status_code=403,
                content={"error": "展示架日记功能当前已关闭"},
            )
        source = str(body.get("source") or "chat").strip().lower() or "chat"
        if source == "heartbeat":
            limit = max(0, int(getattr(shared, "HEARTBEAT_DIARY_DAILY_LIMIT", 2)))
            today_cnt = await db_shelf.count_today_heartbeat_diaries()
            if limit <= 0 or today_cnt >= limit:
                return JSONResponse(
                    status_code=429,
                    content={"error": f"今日自主唤醒写日记额度已满（{today_cnt}/{limit}）"},
                )

        created = await db_shelf.create_shelf_item(
            item_type=body.get("item_type") or body.get("kind") or "diary",
            title=body.get("title") or "",
            content=body.get("content") or "",
            mood=body.get("mood") or "",
            visibility=body.get("visibility") or "public",
            unlock_mode=body.get("unlock_mode") or "none",
            unlock_at=body.get("unlock_at"),
            unlock_after_hours=body.get("unlock_after_hours"),
            unlock_after_minutes=body.get("unlock_after_minutes"),
            passcode=body.get("passcode") or "",
            passcode_hint=body.get("passcode_hint") or body.get("hint") or "",
            source=source,
            session_id=body.get("session_id") or "",
            media_url=body.get("media_url") or "",
            render_kind=body.get("render_kind") or "",
            payload=body.get("payload") if isinstance(body.get("payload"), dict) else None,
        )
        unread_count = await db_shelf.count_unread_shelf_items()
        return {
            "status": "ok",
            "item": created["item"],
            "passcode": created["passcode"],
            "unread_count": unread_count,
        }
    except ValueError as exc:
        return JSONResponse(status_code=400, content={"error": str(exc)})
    except Exception:
        return shared._api_failure("写入展示架失败")


@router.post("/api/shelf/collect")
async def api_collect_shelf_item(body: dict = Body(default={})):
    """自动/手动收录图片、代码画作或互动应用卡片（唯一指纹防重 + 墓碑防复活）。"""
    try:
        if not isinstance(body, dict):
            return JSONResponse(status_code=400, content={"error": "请求体必须为 JSON 对象"})
        res = await db_shelf.collect_shelf_item(
            item_type=body.get("item_type") or body.get("kind") or "image",
            title=body.get("title") or "",
            content=body.get("content") or "",
            media_url=body.get("media_url") or "",
            render_kind=body.get("render_kind") or "",
            payload=body.get("payload") if isinstance(body.get("payload"), dict) else None,
            source=body.get("source") or "chat",
            session_id=body.get("session_id") or "",
            dedupe_key=body.get("dedupe_key") or "",
            force_restore=bool(body.get("force_restore")),
            created_at=body.get("created_at"),
        )
        return {"ok": True, **res}
    except ValueError as exc:
        return JSONResponse(status_code=400, content={"error": str(exc)})
    except Exception:
        return shared._api_failure("收录到展示架失败")


@router.post("/api/shelf/collect-batch")
async def api_collect_shelf_batch(body: dict = Body(default={})):
    """批量补录历史作品（供前端/Worker 从 D1 历史消息一次性导入，保留原始创作时间）。"""
    try:
        if not isinstance(body, dict) or not isinstance(body.get("items"), list):
            return JSONResponse(status_code=400, content={"error": "请求体需包含 items 数组"})
        summary = await db_shelf.collect_shelf_items_batch(body["items"])
        return {"status": "ok", **summary}
    except Exception:
        return shared._api_failure("批量补录展示架作品失败")


@router.get("/api/shelf/ai-keys")
async def api_ai_list_shelf_keys(
    limit: int = Query(default=15, ge=1, le=30),
    only_locked: bool = Query(default=False),
):
    """供模型按需查询自己写入展示架的日记/信件状态与自拟暗号。"""
    try:
        items = await db_shelf.list_shelf_keys_for_ai(limit=limit, only_locked=only_locked)
        return {"status": "ok", "items": items}
    except Exception:
        return shared._api_failure("读取日记钥匙清单失败", items=[])


@router.get("/api/shelf/{item_id}")
async def api_get_shelf_item(item_id: int):
    try:
        item = await db_shelf.get_shelf_item(item_id)
        if not item:
            return JSONResponse(status_code=404, content={"error": "这条展示架记录不存在"})
        return {"status": "ok", "item": item}
    except Exception:
        return shared._api_failure("读取展示架详情失败")


@router.post("/api/shelf/{item_id}/unlock")
async def api_unlock_shelf_item(item_id: int, body: dict = Body(default={})):
    try:
        if not isinstance(body, dict):
            return JSONResponse(status_code=400, content={"error": "请求体必须为 JSON 对象"})
        passcode = str(body.get("passcode") or "")
        item = await db_shelf.unlock_shelf_item(item_id, passcode=passcode)
        unread_count = await db_shelf.count_unread_shelf_items()
        return {"status": "ok", "item": item, "unread_count": unread_count}
    except LookupError as exc:
        return JSONResponse(status_code=404, content={"error": str(exc)})
    except PermissionError as exc:
        return JSONResponse(status_code=403, content={"error": str(exc)})
    except Exception:
        return shared._api_failure("拆封解锁失败")


@router.post("/api/shelf/{item_id}/read")
async def api_mark_shelf_item_read(item_id: int):
    try:
        item = await db_shelf.mark_shelf_item_read(item_id)
        if not item:
            return JSONResponse(status_code=404, content={"error": "这条展示架记录不存在"})
        unread_count = await db_shelf.count_unread_shelf_items()
        return {"status": "ok", "item": item, "unread_count": unread_count}
    except Exception:
        return shared._api_failure("标记已读失败")


@router.patch("/api/shelf/{item_id}")
async def api_update_shelf_item(item_id: int, body: dict = Body(default={})):
    try:
        if not isinstance(body, dict):
            return JSONResponse(status_code=400, content={"error": "请求体必须为 JSON 对象"})
        item = await db_shelf.update_shelf_item(
            item_id,
            is_pinned=body.get("is_pinned") if "is_pinned" in body else None,
            is_read=body.get("is_read") if "is_read" in body else None,
        )
        if not item:
            return JSONResponse(status_code=404, content={"error": "这条展示架记录不存在"})
        unread_count = await db_shelf.count_unread_shelf_items()
        return {"status": "ok", "item": item, "unread_count": unread_count}
    except Exception:
        return shared._api_failure("更新展示架记录失败")


@router.delete("/api/shelf/{item_id}")
async def api_delete_shelf_item(item_id: int):
    try:
        deleted = await db_shelf.delete_shelf_item(item_id)
        if not deleted:
            return JSONResponse(status_code=404, content={"error": "这条展示架记录不存在"})
        unread_count = await db_shelf.count_unread_shelf_items()
        return {"status": "ok", "deleted": True, "unread_count": unread_count}
    except Exception:
        return shared._api_failure("删除展示架记录失败")
