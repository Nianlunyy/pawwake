"""WebSocket and status routes for the remote `agy_box` daemon."""

import asyncio
import logging

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

import agy_bridge
import auth

logger = logging.getLogger(__name__)
router = APIRouter()

WS_RECEIVE_TIMEOUT_SECONDS = agy_bridge.BOX_STALE_SECONDS + 20.0


@router.websocket("/ws/agy-box")
async def agy_box_websocket(websocket: WebSocket):
    """Accept outbound WebSocket connection from `agy_box` after Bearer token auth."""
    auth_header = websocket.headers.get("authorization", "")
    scheme, separator, token = auth_header.partition(" ")
    token_str = token.strip() if (separator and scheme.lower() == "bearer") else ""
    if not auth.verify_agy_box_token(token_str):
        await websocket.close(code=4401, reason="Unauthorized")
        return

    await websocket.accept()
    await agy_bridge.hub.register(websocket)
    logger.info("AGY 盒子 WebSocket 已建立连接")
    try:
        while True:
            data = await asyncio.wait_for(
                websocket.receive_json(),
                timeout=WS_RECEIVE_TIMEOUT_SECONDS,
            )
            await agy_bridge.hub.handle_message(websocket, data)
    except asyncio.TimeoutError:
        logger.warning(
            "AGY 盒子 WebSocket 超过 %.0fs 未收到任何心跳或消息，主动关闭僵尸连接",
            WS_RECEIVE_TIMEOUT_SECONDS,
        )
        try:
            await websocket.close(code=4002, reason="Heartbeat timeout")
        except Exception:
            pass
    except WebSocketDisconnect as exc:
        logger.info("AGY 盒子 WebSocket 断开: code=%s reason=%s", exc.code, exc.reason or "")
    except Exception as exc:
        logger.warning("AGY 盒子 WebSocket 异常断开: %s: %s", type(exc).__name__, exc)
    finally:
        await agy_bridge.hub.unregister(websocket)


@router.get("/api/agy-box/status")
async def get_agy_box_status():
    """Return online status and advertised models of the connected `agy_box`."""
    return agy_bridge.hub.status()


@router.get("/api/agy-box/usage")
async def get_agy_box_usage(force: bool = False):
    """Query Antigravity remaining quota from the connected `agy_box`."""
    return await agy_bridge.hub.query_quota(force=force)


@router.post("/api/agy-box/disconnect")
async def disconnect_agy_box():
    """Force-disconnect the currently attached `agy_box` WebSocket."""
    disconnected = await agy_bridge.hub.force_disconnect()
    return {"status": "ok", "disconnected": disconnected}
