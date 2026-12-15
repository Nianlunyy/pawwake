"""Local loopback HTTP proxy injecting Bearer auth and optional WARP SOCKS5 for Pawwake MCP."""

from __future__ import annotations

import asyncio
import logging
from urllib.parse import urlsplit

import httpx

logger = logging.getLogger(__name__)

_HOP_BY_HOP_HEADERS = frozenset({
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
})


class LocalMcpProxy:
    """Loopback reverse proxy (`127.0.0.1:<port>/mcp`) -> remote Render `/mcp`.

    Keeps the strong Bearer token in memory only (never written to workspace files)
    and routes only MCP traffic through WARP SOCKS5 if configured, leaving `agy`
    direct on clean native IPv6.
    """

    def __init__(
        self,
        target_mcp_url: str,
        bearer_token: str,
        *,
        proxy_url: str = "",
        timeout: float = 150.0,
    ) -> None:
        self.target_mcp_url = target_mcp_url.rstrip("/")
        parts = urlsplit(self.target_mcp_url)
        self.target_origin = f"{parts.scheme}://{parts.netloc}"
        self.target_path = parts.path or "/mcp"
        self.bearer_token = bearer_token
        self.proxy_url = proxy_url.strip() or None
        self.timeout = timeout
        self._server: asyncio.AbstractServer | None = None
        self._client: httpx.AsyncClient | None = None
        self.port: int = 0

    @property
    def local_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/mcp"

    async def start(self) -> None:
        self._client = httpx.AsyncClient(
            proxy=self.proxy_url,
            timeout=self.timeout,
            follow_redirects=False,
        )
        self._server = await asyncio.start_server(self._handle_client, "127.0.0.1", 0)
        sock = self._server.sockets[0]
        self.port = int(sock.getsockname()[1])
        logger.info("Local MCP proxy listening on %s -> %s", self.local_url, self.target_mcp_url)

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def _handle_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            raw_head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=15.0)
        except Exception:
            writer.close()
            return

        try:
            head_text = raw_head.decode("latin-1")
            lines = head_text.split("\r\n")
            req_line = lines[0].split(" ", 2)
            if len(req_line) < 2:
                writer.close()
                return
            method, path = req_line[0].upper(), req_line[1]

            in_headers: dict[str, str] = {}
            content_length = 0
            for line in lines[1:]:
                if ":" not in line:
                    continue
                k, v = line.split(":", 1)
                lk = k.strip().lower()
                val = v.strip()
                if lk == "content-length":
                    try:
                        content_length = max(0, int(val))
                    except ValueError:
                        content_length = 0
                if lk not in _HOP_BY_HOP_HEADERS and lk != "authorization":
                    in_headers[k.strip()] = val

            body = b""
            if content_length > 0:
                body = await asyncio.wait_for(reader.readexactly(content_length), timeout=15.0)

            # Map `/mcp` to target_mcp_url; allow `/.well-known/*` probes cleanly
            if path.startswith("/mcp"):
                suffix = path[4:]
                upstream_url = f"{self.target_mcp_url}{suffix}"
            else:
                upstream_url = f"{self.target_origin}{path}"

            if self.bearer_token:
                in_headers["Authorization"] = f"Bearer {self.bearer_token}"

            resp = await self._client.request(
                method,
                upstream_url,
                headers=in_headers,
                content=body if body else None,
            )

            resp_bytes = resp.content
            reason = resp.reason_phrase or "OK"
            out_lines = [f"HTTP/1.1 {resp.status_code} {reason}"]
            for k, v in resp.headers.items():
                if k.lower() in _HOP_BY_HOP_HEADERS or k.lower() == "content-encoding":
                    continue
                out_lines.append(f"{k}: {v}")
            out_lines.append(f"Content-Length: {len(resp_bytes)}")
            out_lines.append("Connection: close")
            head_out = ("\r\n".join(out_lines) + "\r\n\r\n").encode("latin-1")
            writer.write(head_out + resp_bytes)
            await writer.drain()
        except Exception as exc:
            logger.debug("Loopback MCP proxy error: %s", exc)
            err_body = b'{"error": "mcp_proxy_upstream_error"}'
            writer.write(
                b"HTTP/1.1 502 Bad Gateway\r\nContent-Type: application/json\r\n"
                + f"Content-Length: {len(err_body)}\r\nConnection: close\r\n\r\n".encode("ascii")
                + err_body
            )
            try:
                await writer.drain()
            except Exception:
                pass
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass
