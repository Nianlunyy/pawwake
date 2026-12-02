"""WebSocket and status routes for the remote `agy_box` daemon."""

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

import agy_bridge
import auth

router = APIRouter()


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
    try:
        while True:
            data = await websocket.receive_json()
            await agy_bridge.hub.handle_message(websocket, data)
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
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
