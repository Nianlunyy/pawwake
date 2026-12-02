"""Cloud-side bridge between Pawwake chat routes and the remote `agy_box` daemon."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import time
import uuid
from typing import Any, AsyncIterator

import partition_engine
import thought_guard

logger = logging.getLogger(__name__)

AGY_MODEL_PREFIX = "agy/"
BOX_STALE_SECONDS = 70.0
PRE_STREAM_TIMEOUT_SECONDS = 120.0
TURN_TOTAL_TIMEOUT_SECONDS = 300.0

PAWWAKE_MCP_TOOLS: tuple[str, ...] = (
    "add_memory",
    "search_memories",
    "list_recent_memories",
    "get_memory",
    "update_memory",
    "delete_memory",
    "restore_memory",
    "pin_memory",
    "unpin_memory",
    "get_memory_summary",
    "recall_conversation_snippets",
    "draw_secret_cards",
    "read_xiaohongshu_note",
    "browse_xiaohongshu",
    "get_xiaohongshu_user_notes",
    "deliver_to_frontend",
)

_PAWWAKE_DECLARED_TOOLS = [
    {"type": "function", "function": {"name": name}} for name in PAWWAKE_MCP_TOOLS
]
_THINKING_LEVELS = {"low", "medium", "high", "xhigh"}
_AGY_MODEL_PREFIX_RE = re.compile(r"^(?:[a-z0-9_-]+/)?agy/(.*)$", re.IGNORECASE)
_DATA_URI_IMAGE_RE = re.compile(
    r"^data:(image/[a-zA-Z0-9.+-]+);base64,([A-Za-z0-9+/=\s]+)$",
    re.IGNORECASE,
)


class AgyPreStreamFallbackError(RuntimeError):
    """Raised when AGY fails before emitting visible content so Vertex can take over."""


def _extract_agy_model_tail(model: str) -> str | None:
    if not isinstance(model, str):
        return None
    match = _AGY_MODEL_PREFIX_RE.match(model.strip())
    if not match:
        return None
    return match.group(1).strip()


def is_agy_model(model: str) -> bool:
    """Return True when the requested model selects the `agy/*` (or `<provider>/agy/*`) channel."""
    return _extract_agy_model_tail(model) is not None


def parse_agy_model_spec(
    raw_model: str, fallback_effort: str = ""
) -> tuple[str | None, str | None]:
    """Parse `[<provider>/]agy/<family>[-<level>]` into `(model_family, thought_level)`."""
    effort = (fallback_effort or "").strip().lower()
    if effort == "minimal":
        effort = "low"
    if effort not in _THINKING_LEVELS:
        effort = ""

    tail = _extract_agy_model_tail(raw_model)
    raw = tail if tail is not None else (raw_model or "").strip()

    if not raw or raw.lower() == "default":
        return None, (effort or None)

    for lvl in ("xhigh", "high", "medium", "low"):
        suffix = f"-{lvl}"
        if raw.lower().endswith(suffix) and len(raw) > len(suffix):
            family = raw[: -len(suffix)]
            return family, (effort or lvl)

    return raw, (effort or None)


def _extract_text_blocks(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                txt = str(item.get("text") or "").strip()
                if txt:
                    parts.append(txt)
        return "\n\n".join(parts)
    return ""


def _split_user_content_and_images(content: Any) -> tuple[str, list[dict[str, str]]]:
    if isinstance(content, str):
        return content, []
    if not isinstance(content, list):
        return "", []

    text_parts: list[str] = []
    images: list[dict[str, str]] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        btype = block.get("type")
        if btype == "text":
            txt = str(block.get("text") or "")
            if txt:
                text_parts.append(txt)
        elif btype == "image_url":
            img_obj = block.get("image_url")
            url = img_obj.get("url", "") if isinstance(img_obj, dict) else ""
            match = _DATA_URI_IMAGE_RE.match(str(url).strip())
            if match:
                images.append(
                    {
                        "mime_type": match.group(1).lower(),
                        "data": re.sub(r"\s+", "", match.group(2)),
                    }
                )
    return "\n\n".join(text_parts), images


def build_agy_turn_payload(
    body_messages: list[dict],
    *,
    session_id: str,
    model: str,
    thought_level: str | None,
    turn_id: str,
) -> dict:
    """Split partitioned OpenAI messages into structured companion seed + current prompt."""
    system_parts: list[str] = []
    non_system: list[dict] = []
    for msg in body_messages or []:
        if not isinstance(msg, dict):
            continue
        if msg.get("role") == "system":
            txt = _extract_text_blocks(msg.get("content"))
            if txt:
                system_parts.append(txt)
        else:
            non_system.append(msg)

    system_prompt = "\n\n".join(system_parts)

    # Extract summary blocks injected by partition_engine (and skip canned ack)
    summary_blocks: list[str] = []
    idx = 0
    if non_system and non_system[0].get("role") == "user":
        first_content = non_system[0].get("content")
        first_text = _extract_text_blocks(first_content)
        if first_text.startswith(partition_engine.SUMMARY_CONTEXT_HEADER):
            if isinstance(first_content, list):
                for block in first_content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        btxt = str(block.get("text") or "").strip()
                        if btxt and btxt != partition_engine.SUMMARY_CONTEXT_HEADER:
                            summary_blocks.append(btxt)
            else:
                stripped = first_text[len(partition_engine.SUMMARY_CONTEXT_HEADER):].strip()
                if stripped:
                    summary_blocks.append(stripped)
            idx = 1
            if (
                idx < len(non_system)
                and non_system[idx].get("role") == "assistant"
                and _extract_text_blocks(non_system[idx].get("content"))
                == "好的，我已了解之前的对话内容。"
            ):
                idx += 1

    remaining = non_system[idx:]

    # Current turn user message is the trailing user message
    prompt_text = ""
    images: list[dict[str, str]] = []
    if remaining and remaining[-1].get("role") == "user":
        current_user_msg = remaining.pop()
        prompt_text, images = _split_user_content_and_images(
            current_user_msg.get("content")
        )

    history_turns: list[dict[str, str]] = []
    for msg in remaining:
        role = msg.get("role")
        if role not in {"user", "assistant"}:
            continue
        txt = _extract_text_blocks(msg.get("content"))
        if not txt:
            continue
        history_turns.append({"role": role, "content": txt})

    system_blob = system_prompt + "\n---\n" + "\n".join(summary_blocks)
    system_hash = hashlib.sha256(system_blob.encode("utf-8")).hexdigest()[:16]
    turn_hashes = [
        hashlib.sha256(f"{m['role']}:{m['content']}".encode("utf-8")).hexdigest()[:16]
        for m in history_turns
    ]

    model_family, parsed_level = parse_agy_model_spec(model, thought_level or "")
    return {
        "type": "turn_start",
        "turn_id": turn_id,
        "session_id": session_id,
        "model": model_family or "default",
        "thought_level": parsed_level or "",
        "system_prompt": system_prompt,
        "summary_blocks": summary_blocks,
        "history_turns": history_turns,
        "system_hash": system_hash,
        "turn_hashes": turn_hashes,
        "prompt_text": prompt_text,
        "images": images,
    }


class AgyBoxHub:
    """In-memory single-box WebSocket hub managing active connection & turn streams."""

    def __init__(self) -> None:
        self._ws: Any = None
        self._box_name: str = ""
        self._agy_version: str = ""
        self._models: list[str] = []
        self._mcp_enabled: bool = False
        self._connected_at: float | None = None
        self._last_seen_at: float | None = None
        self._pending_turns: dict[str, asyncio.Queue] = {}
        self._lock = asyncio.Lock()

    async def register(self, ws: Any, hello_data: dict | None = None) -> None:
        old_ws = None
        old_queues: list[asyncio.Queue] = []
        async with self._lock:
            if self._ws is not None and self._ws is not ws:
                old_ws = self._ws
                old_queues = list(self._pending_turns.values())
                self._pending_turns.clear()
            self._ws = ws
            now = time.monotonic()
            self._connected_at = now
            self._last_seen_at = now
            self._apply_hello_locked(hello_data or {})

        for q in old_queues:
            await q.put({"type": "error", "error": "盒子连接已被新实例接管"})
        if old_ws is not None:
            try:
                await old_ws.close(code=4000, reason="Replaced by newer agy_box connection")
            except Exception:
                pass

    def _apply_hello_locked(self, data: dict) -> None:
        if "box_name" in data:
            self._box_name = str(data.get("box_name") or "")[:128]
        if "agy_version" in data:
            self._agy_version = str(data.get("agy_version") or "")[:64]
        if isinstance(data.get("models"), list):
            self._models = [str(m) for m in data["models"] if isinstance(m, str)]
        if "mcp_enabled" in data:
            self._mcp_enabled = bool(data.get("mcp_enabled"))

    async def unregister(self, ws: Any) -> None:
        queues: list[asyncio.Queue] = []
        async with self._lock:
            if self._ws is not ws:
                return
            self._ws = None
            self._connected_at = None
            queues = list(self._pending_turns.values())
            self._pending_turns.clear()
        for q in queues:
            await q.put({"type": "error", "error": "AGY 盒子连接已断开"})

    def touch(self) -> None:
        if self._ws is not None:
            self._last_seen_at = time.monotonic()

    def is_online(self, max_stale_seconds: float = BOX_STALE_SECONDS) -> bool:
        if self._ws is None or self._last_seen_at is None:
            return False
        return (time.monotonic() - self._last_seen_at) <= max_stale_seconds

    def status(self) -> dict:
        now = time.monotonic()
        last_seen_ago = (
            round(max(0.0, now - self._last_seen_at), 1)
            if self._last_seen_at is not None
            else None
        )
        connected_seconds = (
            round(max(0.0, now - self._connected_at), 1)
            if self._connected_at is not None and self._ws is not None
            else None
        )
        return {
            "online": self.is_online(),
            "connected": self._ws is not None,
            "box_name": self._box_name or None,
            "agy_version": self._agy_version or None,
            "models": list(self._models),
            "mcp_enabled": self._mcp_enabled,
            "last_seen_ago_seconds": last_seen_ago,
            "connected_seconds": connected_seconds,
            "active_turns": len(self._pending_turns),
        }

    async def force_disconnect(self) -> bool:
        async with self._lock:
            ws = self._ws
        if ws is None:
            return False
        try:
            await ws.close(code=4001, reason="Disconnected by Dashboard")
        except Exception:
            pass
        await self.unregister(ws)
        return True

    async def handle_message(self, ws: Any, data: dict) -> None:
        if not isinstance(data, dict):
            return
        self.touch()
        msg_type = data.get("type")
        if msg_type == "hello":
            async with self._lock:
                if self._ws is ws:
                    self._apply_hello_locked(data)
            return
        if msg_type == "ping":
            try:
                await ws.send_json({"type": "pong", "ts": data.get("ts")})
            except Exception:
                pass
            return

        turn_id = str(data.get("turn_id") or "")
        if not turn_id:
            return
        async with self._lock:
            queue = self._pending_turns.get(turn_id)
        if queue is not None:
            await queue.put(data)

    async def _start_turn(self, payload: dict) -> tuple[Any, asyncio.Queue]:
        turn_id = str(payload["turn_id"])
        queue: asyncio.Queue = asyncio.Queue()
        async with self._lock:
            if not self.is_online():
                raise AgyPreStreamFallbackError("agy_box 离线或心跳超时")
            ws = self._ws
            self._pending_turns[turn_id] = queue
        try:
            await ws.send_json(payload)
        except Exception as exc:
            async with self._lock:
                self._pending_turns.pop(turn_id, None)
            raise AgyPreStreamFallbackError(f"发送请求到 agy_box 失败: {exc}") from exc
        return ws, queue

    async def _finish_turn(self, turn_id: str, ws: Any, *, cancel: bool = False) -> None:
        async with self._lock:
            self._pending_turns.pop(turn_id, None)
        if cancel and ws is not None:
            try:
                await ws.send_json({"type": "turn_cancel", "turn_id": turn_id})
            except Exception:
                pass

    async def stream_turn_events(
        self,
        payload: dict,
        *,
        user_message: str = "",
        result_out: dict | None = None,
        pre_stream_timeout: float = PRE_STREAM_TIMEOUT_SECONDS,
        total_timeout: float = TURN_TOTAL_TIMEOUT_SECONDS,
    ) -> AsyncIterator[tuple[str, Any]]:
        """Stream `(event_type, data)` from agy_box with `thought_guard` protection."""
        turn_id = str(payload.get("turn_id") or uuid.uuid4().hex[:12])
        payload = {**payload, "turn_id": turn_id}
        ws, queue = await self._start_turn(payload)

        start_mono = time.monotonic()
        emitted_visible = False
        holding_prefix = True
        held_text_chunks: list[str] = []
        full_text_parts: list[str] = []
        full_thought_parts: list[str] = []
        saw_tool_call = False
        final_usage: dict = {}
        cancelled_on_exit = False

        try:
            while True:
                now = time.monotonic()
                elapsed = now - start_mono
                rem_total = total_timeout - elapsed
                if rem_total <= 0:
                    raise AgyPreStreamFallbackError("agy_box 响应超时") if not emitted_visible else RuntimeError("agy_box 流式输出超时")
                wait_limit = rem_total if emitted_visible else min(rem_total, max(1.0, pre_stream_timeout - elapsed))

                try:
                    event = await asyncio.wait_for(queue.get(), timeout=wait_limit)
                except asyncio.TimeoutError as exc:
                    if not emitted_visible:
                        cancelled_on_exit = True
                        raise AgyPreStreamFallbackError("agy_box 首字节等待超时") from exc
                    cancelled_on_exit = True
                    raise RuntimeError("agy_box 流式读取超时") from exc

                etype = event.get("type")
                if etype == "thought":
                    chunk = str(event.get("text") or "")
                    if chunk:
                        full_thought_parts.append(chunk)
                        yield ("thought", chunk)
                    continue

                if etype == "tool_call":
                    saw_tool_call = True
                    continue

                if etype == "text":
                    chunk = str(event.get("text") or "")
                    if not chunk:
                        continue
                    full_text_parts.append(chunk)
                    if holding_prefix:
                        held_text_chunks.append(chunk)
                        joined = "".join(full_text_parts)
                        should_flush = not thought_guard.has_suspicious_stream_prefix(joined) or (
                            not saw_tool_call
                            and len(joined) >= 300
                            and not thought_guard.has_reasoning_signal_in_prefix(
                                joined, _PAWWAKE_DECLARED_TOOLS
                            )
                        )
                        if should_flush:
                            holding_prefix = False
                            flushed = "".join(held_text_chunks)
                            held_text_chunks.clear()
                            emitted_visible = True
                            yield ("text", flushed)
                    else:
                        emitted_visible = True
                        yield ("text", chunk)
                    continue

                if etype == "error":
                    err_msg = str(event.get("error") or "agy_box 执行失败")
                    if not emitted_visible:
                        raise AgyPreStreamFallbackError(err_msg)
                    raise RuntimeError(err_msg)

                if etype == "done":
                    if isinstance(event.get("usage"), dict):
                        final_usage = event["usage"]
                    full_text = "".join(full_text_parts).strip()
                    is_leaked = bool(full_text) and thought_guard.is_leaked_tool_reasoning_draft(
                        full_text,
                        declared_tools=_PAWWAKE_DECLARED_TOOLS,
                        after_tool_result=saw_tool_call,
                        user_message=user_message,
                    )
                    if is_leaked:
                        logger.warning("AGY 拦截到异常英文推理草稿 (saw_tool_call=%s)", saw_tool_call)
                        held_text_chunks.clear()
                        full_text_parts.clear()
                        if not emitted_visible:
                            raise AgyPreStreamFallbackError("thought_leak_intercepted")
                        raise RuntimeError("thought_leak_intercepted_mid_stream")

                    if held_text_chunks:
                        flushed = "".join(held_text_chunks)
                        held_text_chunks.clear()
                        emitted_visible = True
                        yield ("text", flushed)

                    if not full_text:
                        if not emitted_visible:
                            raise AgyPreStreamFallbackError("agy_box 返回空正文")
                        raise RuntimeError("agy_box 空正文")

                    if result_out is not None:
                        result_out["assistant_msg"] = full_text
                        result_out["assistant_reasoning"] = "".join(full_thought_parts) or None
                        result_out["usage"] = final_usage
                        result_out["saw_tool_call"] = saw_tool_call
                    yield ("done", final_usage)
                    return
        except asyncio.CancelledError:
            cancelled_on_exit = True
            raise
        finally:
            await self._finish_turn(turn_id, ws, cancel=cancelled_on_exit)

    async def run_turn_collect(
        self,
        payload: dict,
        *,
        user_message: str = "",
        timeout: float = TURN_TOTAL_TIMEOUT_SECONDS,
    ) -> tuple[str, str | None, dict]:
        """Execute a non-streaming AGY turn and return `(assistant_msg, reasoning, usage)`."""
        result_out: dict = {}
        async for _etype, _val in self.stream_turn_events(
            payload,
            user_message=user_message,
            result_out=result_out,
            pre_stream_timeout=timeout,
            total_timeout=timeout,
        ):
            pass
        return (
            result_out.get("assistant_msg", ""),
            result_out.get("assistant_reasoning"),
            result_out.get("usage") or {},
        )


hub = AgyBoxHub()
