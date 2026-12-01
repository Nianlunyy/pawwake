"""Cross-client MCP delivery inbox API routes."""

from fastapi import APIRouter, Body, Query
from fastapi.responses import JSONResponse

import shared
from db import deliveries as db_deliveries

router = APIRouter()


@router.get("/api/deliveries")
async def api_list_deliveries(
    status: str = Query(default="active"),
    limit: int = Query(default=30, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):
    try:
        result = await db_deliveries.list_deliveries(
            status=status,
            limit=limit,
            offset=offset,
        )
        return {"status": "ok", **result}
    except ValueError as exc:
        return JSONResponse(status_code=400, content={"error": str(exc)})
    except Exception:
        return shared._api_failure("读取跨端收件箱失败", deliveries=[], unread_count=0)


@router.get("/api/deliveries/{delivery_id}")
async def api_get_delivery(delivery_id: int):
    try:
        item = await db_deliveries.get_delivery_by_id(delivery_id)
        if not item:
            return JSONResponse(status_code=404, content={"error": "投递包裹不存在"})
        return {"status": "ok", "delivery": item}
    except ValueError as exc:
        return JSONResponse(status_code=400, content={"error": str(exc)})
    except Exception:
        return shared._api_failure("读取投递包裹失败")


@router.patch("/api/deliveries/{delivery_id}")
@router.put("/api/deliveries/{delivery_id}")
async def api_update_delivery(delivery_id: int, body: dict = Body(default={})):
    try:
        if not isinstance(body, dict):
            return JSONResponse(status_code=400, content={"error": "请求体必须为 JSON 对象"})
        updated = await db_deliveries.update_delivery(
            delivery_id,
            title=body.get("title") if "title" in body else None,
            brief=body.get("brief") if "brief" in body else None,
            full_content=body.get("full_content") if "full_content" in body else None,
            tags=body.get("tags") if "tags" in body else None,
            status=body.get("status") if "status" in body else None,
        )
        if not updated:
            return JSONResponse(status_code=404, content={"error": "投递包裹不存在"})
        unread_count = await db_deliveries.count_unread_deliveries()
        return {"status": "ok", "delivery": updated, "unread_count": unread_count}
    except ValueError as exc:
        return JSONResponse(status_code=400, content={"error": str(exc)})
    except Exception:
        return shared._api_failure("更新投递包裹失败")


@router.delete("/api/deliveries/{delivery_id}")
async def api_delete_delivery(delivery_id: int):
    try:
        deleted = await db_deliveries.delete_delivery(delivery_id)
        if not deleted:
            return JSONResponse(status_code=404, content={"error": "投递包裹不存在"})
        unread_count = await db_deliveries.count_unread_deliveries()
        return {"status": "ok", "deleted": True, "unread_count": unread_count}
    except ValueError as exc:
        return JSONResponse(status_code=400, content={"error": str(exc)})
    except Exception:
        return shared._api_failure("删除投递包裹失败")


@router.post("/api/deliveries/{delivery_id}/inject")
async def api_inject_delivery(delivery_id: int, body: dict = Body(default={})):
    try:
        if not isinstance(body, dict):
            return JSONResponse(status_code=400, content={"error": "请求体必须为 JSON 对象"})
        result = await db_deliveries.inject_delivery_to_session(
            delivery_id,
            session_id=body.get("session_id"),
            title=body.get("title") if "title" in body else None,
            brief=body.get("brief") if "brief" in body else None,
            full_content=body.get("full_content") if "full_content" in body else None,
        )
        unread_count = await db_deliveries.count_unread_deliveries()
        return {"status": "ok", **result, "unread_count": unread_count}
    except LookupError as exc:
        return JSONResponse(status_code=404, content={"error": str(exc)})
    except ValueError as exc:
        return JSONResponse(status_code=400, content={"error": str(exc)})
    except Exception:
        return shared._api_failure("注入对话胶囊失败")


@router.post("/api/deliveries/{delivery_id}/save-memory")
async def api_save_delivery_to_memory(delivery_id: int, body: dict = Body(default={})):
    try:
        if not isinstance(body, dict):
            return JSONResponse(status_code=400, content={"error": "请求体必须为 JSON 对象"})
        raw_imp = body.get("importance", 5)
        importance = int(raw_imp) if not isinstance(raw_imp, bool) else 5
        result = await db_deliveries.save_delivery_to_memory(
            delivery_id,
            importance=importance,
            title=body.get("title") if "title" in body else None,
            brief=body.get("brief") if "brief" in body else None,
        )
        unread_count = await db_deliveries.count_unread_deliveries()
        return {"status": "ok", **result, "unread_count": unread_count}
    except LookupError as exc:
        return JSONResponse(status_code=404, content={"error": str(exc)})
    except (ValueError, RuntimeError) as exc:
        return JSONResponse(status_code=400, content={"error": str(exc)})
    except Exception:
        return shared._api_failure("转存记忆失败")
