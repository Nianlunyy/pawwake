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
from agy_box.session_manager import SingleProcessSessionManager, build_clean_agy_env

logging.basicConfig(
    level=os.environ.get("AGY_BOX_LOG_LEVEL", "INFO"),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("agy_box")

DEFAULT_PING_INTERVAL = 25.0
DEFAULT_PONG_TIMEOUT = 35.0
DEFAULT_IDLE_TTL = 1800.0
DEFAULT_SOCKS5_TIMEOUT = 15.0
DEFAULT_SEND_TIMEOUT = 10.0


def _enable_tcp_keepalive(sock: socket.socket) -> None:
    """Enable TCP keepalive and TCP_NODELAY so half-open tunnels surface quickly."""
    try:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    except OSError:
        pass
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
    except OSError:
        return
    for opt_name, val in (
        ("TCP_KEEPIDLE", 30),
        ("TCP_KEEPINTVL", 10),
        ("TCP_KEEPCNT", 3),
    ):
        opt = getattr(socket, opt_name, None)
        if opt is not None:
            try:
                sock.setsockopt(socket.IPPROTO_TCP, opt, val)
            except OSError:
                pass


async def _recv_exact(loop: asyncio.AbstractEventLoop, sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = await loop.sock_recv(sock, n - len(buf))
        if not chunk:
            raise RuntimeError("SOCKS5 代理提前关闭连接")
        buf.extend(chunk)
    return bytes(buf)


async def _open_socks5_tunnel(
    proxy_url: str,
    target_host: str,
    target_port: int,
    *,
    timeout: float = DEFAULT_SOCKS5_TIMEOUT,
) -> socket.socket:
    """Open a TCP socket to target_host:target_port through a SOCKS5/SOCKS5h proxy."""
    p = urlsplit(proxy_url)
    proxy_host = p.hostname or "127.0.0.1"
    proxy_port = p.port or 40000

    loop = asyncio.get_running_loop()
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setblocking(False)
    _enable_tcp_keepalive(sock)

    async def _handshake() -> None:
        await loop.sock_connect(sock, (proxy_host, proxy_port))
        # SOCKS5 greeting: version=5, nmethods=1, method=0 (no auth)
        await loop.sock_sendall(sock, b"\x05\x01\x00")
        resp = await _recv_exact(loop, sock, 2)
        if resp[0] != 5 or resp[1] != 0:
            raise RuntimeError(f"SOCKS5 握手失败: {resp!r}")

        host_bytes = target_host.encode("idna")
        req = (
            b"\x05\x01\x00\x03"
            + bytes([len(host_bytes)])
            + host_bytes
            + struct.pack("!H", target_port)
        )
        await loop.sock_sendall(sock, req)
        hdr = await _recv_exact(loop, sock, 4)
        if hdr[1] != 0:
            raise RuntimeError(f"SOCKS5 CONNECT 失败: {hdr!r}")
        atyp = hdr[3]
        if atyp == 1:
            await _recv_exact(loop, sock, 6)
        elif atyp == 3:
            alen = (await _recv_exact(loop, sock, 1))[0]
            await _recv_exact(loop, sock, alen + 2)
        elif atyp == 4:
            await _recv_exact(loop, sock, 18)

    try:
        await asyncio.wait_for(_handshake(), timeout=timeout)
        return sock
    except asyncio.TimeoutError as exc:
        sock.close()
        raise TimeoutError(f"SOCKS5 隧道握手超时 (>{timeout:.0f}s)") from exc
    except BaseException:
        sock.close()
        raise


def is_heartbeat_stale(
    now: float,
    last_pong_mono: float,
    *,
    ping_interval: float = DEFAULT_PING_INTERVAL,
    pong_timeout: float = DEFAULT_PONG_TIMEOUT,
) -> tuple[bool, float, float]:
    """Return `(is_stale, silent_seconds, threshold)` without resetting on each ping."""
    threshold = max(pong_timeout + ping_interval, ping_interval * 2 + 15.0)
    silent = max(0.0, now - last_pong_mono)
    return silent >= threshold, silent, threshold


def _probe_agy_cli(agy_bin: str) -> tuple[str, list[str]]:
    ver_proc = subprocess.run(
        [agy_bin, "--version"], capture_output=True, text=True, timeout=20, check=True
    )
    version = (ver_proc.stdout or ver_proc.stderr or "").strip().splitlines()[-1]
    models: list[str] = []
    try:
        mod_proc = subprocess.run(
            [agy_bin, "models"], capture_output=True, text=True, timeout=35, check=False
        )
        if mod_proc.returncode == 0:
            for line in (mod_proc.stdout or "").splitlines():
                token = line.strip().split(" ", 1)[0].strip()
                if token and ("-" in token):
                    models.append(token)
    except subprocess.TimeoutExpired:
        logger.warning("agy models 探测超时 (>35s)，跳过模型列表上报直接启动")
    return version, models


def parse_agy_usage_output(stdout_text: str) -> dict:
    """Parse stdout JSON of `agy --print /usage --output-format json`."""
    raw_text = (stdout_text or "").strip()
    if not raw_text:
        raise ValueError("agy /usage 输出为空")
    # 某些版本可能在 JSON 前后打印提示行，优先整段解析，失败时截取最外层 JSON 对象
    try:
        parsed = json.loads(raw_text)
    except ValueError:
        start = raw_text.find("{")
        end = raw_text.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("agy /usage 未返回合法 JSON")
        parsed = json.loads(raw_text[start : end + 1])

    if not isinstance(parsed, dict):
        raise ValueError("agy /usage JSON 顶层不是对象")

    cmd_obj = parsed.get("command") if isinstance(parsed.get("command"), dict) else {}
    data_obj = cmd_obj.get("data") if isinstance(cmd_obj.get("data"), dict) else {}
    raw_groups = data_obj.get("groups") if isinstance(data_obj.get("groups"), list) else []

    groups: list[dict] = []
    for grp in raw_groups:
        if not isinstance(grp, dict):
            continue
        raw_buckets = grp.get("buckets") if isinstance(grp.get("buckets"), list) else []
        buckets: list[dict] = []
        for b in raw_buckets:
            if not isinstance(b, dict):
                continue
            raw_frac = b.get("remaining_fraction")
            frac: float | None = None
            pct: float | None = None
            if isinstance(raw_frac, (int, float)) and not isinstance(raw_frac, bool):
                frac = max(0.0, min(1.0, float(raw_frac)))
                pct = round(frac * 100.0, 1)
            buckets.append(
                {
                    "id": str(b.get("id") or ""),
                    "name": str(b.get("name") or ""),
                    "window": str(b.get("window") or ""),
                    "remaining_fraction": frac,
                    "remaining_percent": pct,
                    "reset_time": str(b.get("reset_time") or ""),
                    "description": str(b.get("description") or ""),
                }
            )
        groups.append(
            {
                "name": str(grp.get("name") or ""),
                "description": str(grp.get("description") or ""),
                "buckets": buckets,
            }
        )

    return {
        "fetched_at": int(time.time()),
        "description": str(data_obj.get("description") or ""),
        "groups": groups,
    }


class AgyQuotaFetcher:
    """Serialized, cached quota fetcher backed by `agy --print /usage --output-format json`."""

    def __init__(
        self,
        agy_bin: str,
        *,
        cache_ttl: float = 180.0,
        min_force_interval: float = 10.0,
        timeout: float = 45.0,
    ) -> None:
        self.agy_bin = agy_bin
        self.cache_ttl = cache_ttl
        self.min_force_interval = min_force_interval
        self.timeout = timeout
        self._lock = asyncio.Lock()
        self._cached: dict | None = None
        self._cached_mono: float = 0.0

    async def fetch(self, *, force: bool = False) -> dict:
        async with self._lock:
            now = time.monotonic()
            age = now - self._cached_mono
            if self._cached is not None:
                if not force and age < self.cache_ttl:
                    return self._cached
                if force and age < self.min_force_interval:
                    return self._cached

            def _lower_priority() -> None:
                try:
                    os.nice(10)
                except Exception:
                    pass

            proc = await asyncio.create_subprocess_exec(
                self.agy_bin,
                "--print",
                "/usage",
                "--output-format",
                "json",
                env=build_clean_agy_env(),
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                preexec_fn=_lower_priority if hasattr(os, "nice") else None,
            )
            try:
                stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=self.timeout)
            except asyncio.TimeoutError as exc:
                try:
                    proc.kill()
                    await proc.wait()
                except Exception:
                    pass
                raise RuntimeError("agy /usage 查询超时") from exc

            stdout_text = (stdout_b or b"").decode("utf-8", errors="ignore")
            stderr_text = (stderr_b or b"").decode("utf-8", errors="ignore").strip()
            if proc.returncode != 0:
                raise RuntimeError(f"agy /usage 失败 (code={proc.returncode}): {stderr_text[-200:]}")

            quota = parse_agy_usage_output(stdout_text)
            self._cached = quota
            self._cached_mono = time.monotonic()
            return quota


async def run_box_forever() -> None:
    ws_url = os.environ["PAWWAKE_WS_URL"].strip()
    mcp_url = os.environ["PAWWAKE_MCP_URL"].strip()
    box_token = os.environ["AGY_BOX_TOKEN"].strip()
    mcp_token = os.environ["AGY_MCP_BEARER_TOKEN"].strip()
    agy_bin = os.environ.get("AGY_BIN", "").strip() or shutil.which("agy") or "/home/pawwake-box/.local/bin/agy"
    proxy_url = os.environ.get("AGY_BOX_PROXY", "").strip()
    box_name = os.environ.get("AGY_BOX_NAME", socket.gethostname())
    ping_interval = float(os.environ.get("AGY_PING_INTERVAL", str(DEFAULT_PING_INTERVAL)))
    pong_timeout = max(30.0, float(os.environ.get("AGY_PONG_TIMEOUT", str(DEFAULT_PONG_TIMEOUT))))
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
    quota_fetcher = AgyQuotaFetcher(agy_bin=agy_bin)

    backoff = 2.0
    try:
        while True:
            ws = None
            tun_sock = None
            idle_task = None
            ping_task = None
            active_turn_task: asyncio.Task | None = None
            last_server_mono = time.monotonic()
            warned_silent = False
            send_lock = asyncio.Lock()

            async def _send_json(obj: dict) -> None:
                async with send_lock:
                    if ws is not None:
                        await asyncio.wait_for(
                            ws.send(json.dumps(obj, ensure_ascii=False)),
                            timeout=DEFAULT_SEND_TIMEOUT,
                        )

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
                logger.info("正在连接 Pawwake 网关: %s", ws_url)
                if proxy_url:
                    tun_sock = await _open_socks5_tunnel(proxy_url, target_host, target_port)
                    connect_kwargs["sock"] = tun_sock
                    connect_kwargs["server_hostname"] = target_host if parsed.scheme == "wss" else None

                ws = await websockets.connect(ws_url, **connect_kwargs)
                tun_sock = None  # Ownership transferred to ws
                backoff = 2.0
                last_server_mono = time.monotonic()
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
                    nonlocal warned_silent
                    try:
                        while True:
                            await asyncio.sleep(ping_interval)
                            now = time.monotonic()
                            stale, silent, threshold = is_heartbeat_stale(
                                now,
                                last_server_mono,
                                ping_interval=ping_interval,
                                pong_timeout=pong_timeout,
                            )
                            if stale:
                                logger.warning(
                                    "WebSocket 心跳静默超时 (已 %.0fs 未收到服务端回包, 阈值 %.0fs)，主动重连",
                                    silent,
                                    threshold,
                                )
                                await ws.close()
                                return
                            if silent > pong_timeout and not warned_silent:
                                warned_silent = True
                                logger.warning(
                                    "WebSocket Pong 延迟 (已 %.0fs 未收到回包)，容忍本次抖动继续保活",
                                    silent,
                                )
                            await _send_json({"type": "ping", "ts": time.time()})
                    except asyncio.CancelledError:
                        raise
                    except websockets.exceptions.ConnectionClosed:
                        return
                    except Exception as ping_exc:
                        safe_perr = scrub_secrets(str(ping_exc), box_token, mcp_token)
                        logger.warning(
                            "WebSocket 心跳发送异常 (%s%s)，主动断开重连",
                            type(ping_exc).__name__,
                            f": {safe_perr}" if safe_perr else "",
                        )
                        try:
                            await asyncio.wait_for(ws.close(), timeout=5.0)
                        except Exception:
                            pass

                async def _idle_loop() -> None:
                    while True:
                        await asyncio.sleep(60.0)
                        await session_mgr.reap_if_idle()

                ping_task = asyncio.create_task(_ping_loop())
                idle_task = asyncio.create_task(_idle_loop())

                async for raw in ws:
                    last_server_mono = time.monotonic()
                    warned_silent = False
                    data = json.loads(raw)
                    mtype = data.get("type")
                    if mtype == "pong":
                        continue
                    elif mtype == "turn_cancel":
                        if active_turn_task and not active_turn_task.done():
                            active_turn_task.cancel()
                    elif mtype == "quota_query":
                        req_id = str(data.get("request_id") or "")
                        force_flag = bool(data.get("force", False))

                        async def _handle_quota(rid: str, force: bool) -> None:
                            try:
                                quota = await quota_fetcher.fetch(force=force)
                                await _send_json({"type": "quota_result", "request_id": rid, "quota": quota})
                            except Exception as q_exc:
                                safe_qerr = scrub_secrets(str(q_exc), box_token, mcp_token)
                                logger.warning("AGY 额度查询失败: %s", safe_qerr)
                                await _send_json({"type": "quota_result", "request_id": rid, "error": safe_qerr})

                        asyncio.create_task(_handle_quota(req_id, force_flag))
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
                err_desc = f"{type(exc).__name__}: {safe_err}" if safe_err else type(exc).__name__
                logger.warning("网关连接中断 (%s)，%.1fs 后重连", err_desc, backoff)
            finally:
                for t in (ping_task, idle_task, active_turn_task):
                    if t is None:
                        continue
                    if not t.done():
                        t.cancel()
                        try:
                            await asyncio.wait_for(t, timeout=5.0)
                        except (asyncio.CancelledError, asyncio.TimeoutError, Exception):
                            pass
                    elif not t.cancelled():
                        try:
                            _ = t.exception()
                        except Exception:
                            pass
                if ws is not None:
                    try:
                        await asyncio.wait_for(ws.close(), timeout=5.0)
                    except Exception:
                        pass
                if tun_sock is not None:
                    try:
                        tun_sock.close()
                    except Exception:
                        pass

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
