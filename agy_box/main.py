"""Standalone cloud-box entrypoint: outbound WebSocket (25s ping) + single-process `agy acp`."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import socket
import struct
import subprocess
import time
from urllib.parse import urlsplit

import websockets

from agy_box.mcp_proxy import LocalMcpProxy
from agy_box.permissions import scrub_secrets, verify_cli_settings
from agy_box.session_manager import SingleProcessSessionManager

logging.basicConfig(
    level=os.environ.get("AGY_BOX_LOG_LEVEL", "INFO"),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("agy_box")

DEFAULT_PING_INTERVAL = 25.0
DEFAULT_PONG_TIMEOUT = 10.0
DEFAULT_IDLE_TTL = 1800.0


async def _open_socks5_tunnel(proxy_url: str, target_host: str, target_port: int) -> socket.socket:
    """Open a TCP socket to target_host:target_port through a SOCKS5/SOCKS5h proxy."""
    p = urlsplit(proxy_url)
    proxy_host = p.hostname or "127.0.0.1"
    proxy_port = p.port or 40000

    loop = asyncio.get_running_loop()
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setblocking(False)
    try:
        await loop.sock_connect(sock, (proxy_host, proxy_port))
        # SOCKS5 greeting: version=5, nmethods=1, method=0 (no auth)
        await loop.sock_sendall(sock, b"\x05\x01\x00")
        resp = await loop.sock_recv(sock, 2)
        if len(resp) < 2 or resp[0] != 5 or resp[1] != 0:
            raise RuntimeError(f"SOCKS5 握手失败: {resp!r}")

        host_bytes = target_host.encode("idna")
        req = (
            b"\x05\x01\x00\x03"
            + bytes([len(host_bytes)])
            + host_bytes
            + struct.pack("!H", target_port)
        )
        await loop.sock_sendall(sock, req)
        hdr = await loop.sock_recv(sock, 4)
        if len(hdr) < 4 or hdr[1] != 0:
            raise RuntimeError(f"SOCKS5 CONNECT 失败: {hdr!r}")
        atyp = hdr[3]
        if atyp == 1:
            await loop.sock_recv(sock, 6)
        elif atyp == 3:
            alen = (await loop.sock_recv(sock, 1))[0]
            await loop.sock_recv(sock, alen + 2)
        elif atyp == 4:
            await loop.sock_recv(sock, 18)
        return sock
    except Exception:
        sock.close()
        raise


def _probe_agy_cli(agy_bin: str) -> tuple[str, list[str]]:
    ver_proc = subprocess.run(
        [agy_bin, "--version"], capture_output=True, text=True, timeout=10, check=True
    )
    version = (ver_proc.stdout or ver_proc.stderr or "").strip().splitlines()[-1]
    mod_proc = subprocess.run(
        [agy_bin, "models"], capture_output=True, text=True, timeout=15, check=False
    )
    models: list[str] = []
    if mod_proc.returncode == 0:
        for line in (mod_proc.stdout or "").splitlines():
            token = line.strip().split(" ", 1)[0].strip()
            if token and ("-" in token):
                models.append(token)
    return version, models


async def run_box_forever() -> None:
    ws_url = os.environ["PAWWAKE_WS_URL"].strip()
    mcp_url = os.environ["PAWWAKE_MCP_URL"].strip()
    box_token = os.environ["AGY_BOX_TOKEN"].strip()
    mcp_token = os.environ["AGY_MCP_BEARER_TOKEN"].strip()
    agy_bin = os.environ.get("AGY_BIN", "").strip() or shutil.which("agy") or "/home/pawwake-box/.local/bin/agy"
    proxy_url = os.environ.get("AGY_BOX_PROXY", "").strip()
    box_name = os.environ.get("AGY_BOX_NAME", socket.gethostname())
    ping_interval = float(os.environ.get("AGY_PING_INTERVAL", str(DEFAULT_PING_INTERVAL)))
    pong_timeout = float(os.environ.get("AGY_PONG_TIMEOUT", str(DEFAULT_PONG_TIMEOUT)))
    idle_ttl = float(os.environ.get("AGY_SESSION_IDLE_TTL", str(DEFAULT_IDLE_TTL)))

    # 启动前硬校验：settings.json 必须启用禁写/禁命令规则
    verify_cli_settings()
    agy_version, models = _probe_agy_cli(agy_bin)
    logger.info("AGY CLI 就绪: version=%s, models=%d", agy_version, len(models))

    mcp_proxy = LocalMcpProxy(mcp_url, mcp_token, proxy_url=proxy_url)
    await mcp_proxy.start()

    session_mgr = SingleProcessSessionManager(
        agy_bin=agy_bin,
        loopback_mcp_url=mcp_proxy.local_url,
        idle_ttl_seconds=idle_ttl,
        secrets_to_mask=(box_token, mcp_token),
    )

    backoff = 2.0
    try:
        while True:
            ws = None
            idle_task = None
            ping_task = None
            active_turn_task: asyncio.Task | None = None
            last_pong_mono = time.monotonic()
            waiting_pong_since: float | None = None
            send_lock = asyncio.Lock()

            async def _send_json(obj: dict) -> None:
                async with send_lock:
                    if ws is not None:
                        await ws.send(json.dumps(obj, ensure_ascii=False))

            try:
                parsed = urlsplit(ws_url)
                target_host = parsed.hostname or ""
                target_port = parsed.port or (443 if parsed.scheme == "wss" else 80)
                connect_kwargs: dict = {
                    "additional_headers": {"Authorization": f"Bearer {box_token}"},
                    "open_timeout": 20,
                    "close_timeout": 5,
                    "ping_interval": None,  # Use explicit 25s JSON ping/pong below
                    "max_size": 16 * 1024 * 1024,
                }
                tun_sock = None
                if proxy_url:
                    tun_sock = await _open_socks5_tunnel(proxy_url, target_host, target_port)
                    connect_kwargs["sock"] = tun_sock
                    connect_kwargs["server_hostname"] = target_host if parsed.scheme == "wss" else None

                logger.info("正在连接 Pawwake 网关: %s", ws_url)
                ws = await websockets.connect(ws_url, **connect_kwargs)
                backoff = 2.0
                await _send_json(
                    {
                        "type": "hello",
                        "box_name": box_name,
                        "agy_version": agy_version,
                        "models": models,
                        "mcp_enabled": True,
                    }
                )
                logger.info("已连接 Pawwake 网关 (%s)，开启 %.0fs 心跳保活", box_name, ping_interval)

                async def _ping_loop() -> None:
                    nonlocal waiting_pong_since
                    while True:
                        await asyncio.sleep(ping_interval)
                        now = time.monotonic()
                        if waiting_pong_since is not None and (now - waiting_pong_since) > pong_timeout:
                            logger.warning("WebSocket Pong 超时 (>%.0fs)，主动重连", pong_timeout)
                            await ws.close()
                            return
                        waiting_pong_since = now
                        await _send_json({"type": "ping", "ts": time.time()})

                async def _idle_loop() -> None:
                    while True:
                        await asyncio.sleep(60.0)
                        await session_mgr.reap_if_idle()

                ping_task = asyncio.create_task(_ping_loop())
                idle_task = asyncio.create_task(_idle_loop())

                async for raw in ws:
                    data = json.loads(raw)
                    mtype = data.get("type")
                    if mtype == "pong":
                        last_pong_mono = time.monotonic()
                        waiting_pong_since = None
                    elif mtype == "turn_cancel":
                        if active_turn_task and not active_turn_task.done():
                            active_turn_task.cancel()
                    elif mtype == "turn_start":
                        if active_turn_task and not active_turn_task.done():
                            await _send_json(
                                {
                                    "type": "error",
                                    "turn_id": data.get("turn_id"),
                                    "error": "agy_box 当前繁忙（单并发限制）",
                                }
                            )
                            continue
                        active_turn_task = asyncio.create_task(session_mgr.run_turn(data, _send_json))
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                safe_err = scrub_secrets(str(exc), box_token, mcp_token)
                logger.warning("网关连接中断 (%s)，%.1fs 后重连", safe_err, backoff)
            finally:
                for t in (ping_task, idle_task):
                    if t is not None and not t.done():
                        t.cancel()
                        try:
                            await t
                        except (asyncio.CancelledError, Exception):
                            pass
                if active_turn_task is not None and not active_turn_task.done():
                    active_turn_task.cancel()
                    try:
                        await active_turn_task
                    except (asyncio.CancelledError, Exception):
                        pass
                if ws is not None:
                    try:
                        await ws.close()
                    except Exception:
                        pass
                _ = last_pong_mono

            await asyncio.sleep(backoff)
            backoff = min(30.0, backoff * 2)
    finally:
        await session_mgr.teardown_active("shutdown")
        await mcp_proxy.stop()


def main() -> None:
    try:
        asyncio.run(run_box_forever())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
