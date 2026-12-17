"""Single-process ACP session manager for `agy_box` (1GB RAM safe)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import shutil
import signal
import tempfile
import time
from pathlib import Path
from typing import Any, Awaitable, Callable

from agy_box.agent_profile import AGENT_NAME, write_workspace_files
from agy_box.permissions import build_permission_outcome, scrub_secrets

logger = logging.getLogger(__name__)

_SAFE_CHILD_ENV_KEYS = (
    "HOME",
    "PATH",
    "LANG",
    "LC_ALL",
    "TZ",
    "USER",
    "LOGNAME",
    "SHELL",
    "TMPDIR",
    "XDG_CONFIG_HOME",
    "XDG_DATA_HOME",
    "XDG_CACHE_HOME",
    "XDG_STATE_HOME",
    "SSL_CERT_FILE",
    "NODE_EXTRA_CA_CERTS",
)


def build_clean_agy_env(parent: dict[str, str] | None = None) -> dict[str, str]:
    """Build child env for `agy`, keeping clean native IPv6 (excluding proxy env vars)."""
    src = parent if parent is not None else os.environ
    env: dict[str, str] = {"NO_COLOR": "1"}
    for key in _SAFE_CHILD_ENV_KEYS:
        if src.get(key):
            env[key] = src[key]
    if "HOME" not in env:
        env["HOME"] = str(Path.home())
    return env


def _extract_acp_tool_text(val: Any, max_chars: int = 4000) -> str:
    """Extract a readable string from ACP tool input/output fields."""
    if val is None:
        return ""
    if isinstance(val, str):
        return val[:max_chars]
    if isinstance(val, list):
        parts: list[str] = []
        for item in val:
            if isinstance(item, dict):
                if isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif isinstance(item.get("content"), dict) and isinstance(item["content"].get("text"), str):
                    parts.append(item["content"]["text"])
                else:
                    parts.append(json.dumps(item, ensure_ascii=False))
            elif item is not None:
                parts.append(str(item))
        return "\n".join(p for p in parts if p)[:max_chars]
    if isinstance(val, dict):
        if isinstance(val.get("text"), str) and len(val) <= 2:
            return val["text"][:max_chars]
        return json.dumps(val, ensure_ascii=False)[:max_chars]
    return str(val)[:max_chars]


def _normalize_acp_tool_event(update: dict[str, Any], turn_id: str, fallback_seq: int) -> dict[str, Any]:
    """Normalize ACP `tool_call` / `tool_call_update` payload into a compact WS event."""
    call_id = str(update.get("toolCallId") or update.get("id") or f"agy_tc_{turn_id}_{fallback_seq}")
    raw_name = str(update.get("toolName") or update.get("name") or update.get("title") or "").strip()
    raw_input = update.get("rawInput")
    if raw_input is None:
        raw_input = update.get("input")
    if raw_input is None:
        raw_input = update.get("arguments")

    clean_name = raw_name
    for prefix in ("mcp_pawwake_", "mcp__pawwake__", "pawwake/"):
        if clean_name.lower().startswith(prefix):
            clean_name = clean_name[len(prefix):]
            break

    display_input = raw_input
    if clean_name.lower() == "call_mcp_tool" and isinstance(raw_input, dict):
        inner_tool = str(
            raw_input.get("ToolName") or raw_input.get("toolName") or raw_input.get("tool") or ""
        ).strip()
        if inner_tool:
            clean_name = inner_tool
        if "Arguments" in raw_input:
            display_input = raw_input.get("Arguments")
        elif "arguments" in raw_input:
            display_input = raw_input.get("arguments")

    raw_status = str(update.get("status") or "").strip().lower()
    if raw_status in {"completed", "done", "succeeded", "success"}:
        status = "done"
    elif raw_status in {"failed", "error", "cancelled", "canceled", "rejected"}:
        status = "error"
    else:
        status = "executing"

    args_str = _extract_acp_tool_text(display_input, max_chars=2000)

    raw_output = update.get("rawOutput")
    if raw_output is None:
        raw_output = update.get("output")
    if raw_output is None:
        raw_output = update.get("result")
    if raw_output is None and update.get("sessionUpdate") == "tool_call_update":
        raw_output = update.get("content")
    result_str = _extract_acp_tool_text(raw_output, max_chars=4000)

    return {
        "type": "tool_call",
        "turn_id": turn_id,
        "call_id": call_id,
        "name": clean_name or raw_name or "tool",
        "raw_name": raw_name,
        "arguments": args_str,
        "status": status,
        "result": result_str,
    }


def hash_turn_item(role: str, content: str) -> str:
    return hashlib.sha256(f"{role}:{content}".encode("utf-8")).hexdigest()[:16]


def _pick_int(obj: dict[str, Any], *keys: str) -> int | None:
    for key in keys:
        val = obj.get(key)
        if isinstance(val, bool) or val is None:
            continue
        try:
            num = int(val)
        except (TypeError, ValueError):
            continue
        if num >= 0:
            return num
    return None


def normalize_acp_usage(raw_usage: Any) -> dict[str, Any]:
    """Normalize ACP / AGY CLI usage fields into standard OpenAI usage dict."""
    if not isinstance(raw_usage, dict) or not raw_usage:
        return {}

    prompt = _pick_int(raw_usage, "prompt_tokens", "input_tokens", "inputTokens")
    completion = _pick_int(raw_usage, "completion_tokens", "output_tokens", "outputTokens")
    total = _pick_int(raw_usage, "total_tokens", "totalTokens")

    p_details = raw_usage.get("prompt_tokens_details")
    cached = _pick_int(p_details, "cached_tokens") if isinstance(p_details, dict) else None
    if cached is None:
        cached = _pick_int(
            raw_usage,
            "cache_read_tokens",
            "cachedReadTokens",
            "cached_read_tokens",
            "cached_tokens",
            "cachedTokens",
            "prompt_cache_hit_tokens",
        )

    c_details = raw_usage.get("completion_tokens_details")
    reasoning = _pick_int(c_details, "reasoning_tokens") if isinstance(c_details, dict) else None
    if reasoning is None:
        reasoning = _pick_int(
            raw_usage,
            "thinking_tokens",
            "thoughtTokens",
            "thought_tokens",
            "reasoning_tokens",
            "reasoningTokens",
        )

    if (
        (prompt or 0) == 0
        and (completion or 0) == 0
        and (total or 0) == 0
        and (cached or 0) == 0
        and (reasoning or 0) == 0
    ):
        return {}

    p_val = prompt or 0
    c_val = completion or 0
    r_val = reasoning or 0
    t_val = total if (total is not None and total > 0) else (p_val + c_val + r_val)
    if t_val < p_val + c_val:
        t_val = p_val + c_val + r_val

    out: dict[str, Any] = {
        "prompt_tokens": p_val,
        "completion_tokens": c_val,
        "total_tokens": t_val,
    }
    if cached is not None and cached > 0:
        out["prompt_tokens_details"] = {"cached_tokens": cached}
    if r_val > 0:
        out["completion_tokens_details"] = {"reasoning_tokens": r_val}
    return out


class AcpSession:
    """One live `agy acp` child process bound to an isolated temporary workspace."""

    def __init__(
        self,
        *,
        agy_bin: str,
        session_id: str,
        system_hash: str,
        turn_hashes: list[str],
        work_dir: Path,
        loopback_mcp_url: str,
        env: dict[str, str] | None = None,
    ) -> None:
        self.agy_bin = agy_bin
        self.session_id = session_id
        self.system_hash = system_hash
        self.synced_hashes = list(turn_hashes)
        self.last_assistant_hash: str | None = None
        self.work_dir = work_dir
        self.loopback_mcp_url = loopback_mcp_url
        self.env = env if env is not None else build_clean_agy_env()

        self.proc: asyncio.subprocess.Process | None = None
        self.acp_session_id: str | None = None
        self.config_options: list[dict] = []
        self.supports_audio: bool = False
        self.next_id = 0
        self.stderr_tail = ""
        self._stderr_task: asyncio.Task | None = None
        self.last_used_mono = time.monotonic()

    def is_alive(self) -> bool:
        return self.proc is not None and self.proc.returncode is None

    async def start(self, *, initialize_timeout: float = 75.0) -> None:
        cmd = [
            self.agy_bin,
            "acp",
            "--process-per-session",
            "--agent",
            AGENT_NAME,
            "--disable-telemetry",
        ]
        self.proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=str(self.work_dir),
            env=self.env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
            limit=4 * 1024 * 1024,
        )
        self._stderr_task = asyncio.create_task(self._drain_stderr())

        try:
            init = await self._request(
                "initialize",
                {
                    "protocolVersion": 1,
                    "clientCapabilities": {},
                    "clientInfo": {"name": "pawwake-agy-box", "version": "1.0"},
                },
                timeout=initialize_timeout,
            )
            if init.get("protocolVersion") != 1:
                raise RuntimeError(f"ACP 协议版本不兼容: {init.get('protocolVersion')}")
            agent_caps = init.get("agentCapabilities") if isinstance(init.get("agentCapabilities"), dict) else {}
            prompt_caps = agent_caps.get("promptCapabilities") if isinstance(agent_caps.get("promptCapabilities"), dict) else {}
            self.supports_audio = bool(prompt_caps.get("audio"))

            sess = await self._request(
                "session/new",
                {
                    "cwd": str(self.work_dir),
                    "mcpServers": [
                        {
                            "name": "pawwake",
                            "type": "http",
                            "url": self.loopback_mcp_url,
                            "headers": [],
                        }
                    ],
                },
                timeout=initialize_timeout,
            )
            self.acp_session_id = str(sess.get("sessionId") or "")
            if not self.acp_session_id:
                raise RuntimeError("ACP session/new 未返回 sessionId")
            self.config_options = list(sess.get("configOptions") or [])
            self.last_used_mono = time.monotonic()
        except BaseException:
            await self.close()
            raise

    async def _drain_stderr(self) -> None:
        if self.proc is None or self.proc.stderr is None:
            return
        try:
            while True:
                chunk = await self.proc.stderr.read(4096)
                if not chunk:
                    break
                text = chunk.decode("utf-8", errors="ignore")
                self.stderr_tail = (self.stderr_tail + text)[-4000:]
        except Exception:
            pass

    async def _send(self, payload: dict[str, Any]) -> None:
        if self.proc is None or self.proc.stdin is None or self.proc.returncode is not None:
            raise RuntimeError("agy acp 进程已退出")
        line = (json.dumps({"jsonrpc": "2.0", **payload}, ensure_ascii=False) + "\n").encode("utf-8")
        self.proc.stdin.write(line)
        await self.proc.stdin.drain()

    async def _read_message(self, timeout: float | None = None) -> dict[str, Any]:
        if self.proc is None or self.proc.stdout is None:
            raise RuntimeError("agy acp stdout 不可用")
        while True:
            coro = self.proc.stdout.readline()
            raw = await (asyncio.wait_for(coro, timeout=timeout) if timeout else coro)
            if not raw:
                raise RuntimeError(
                    f"agy acp 连接提前关闭 (code={self.proc.returncode}): {self.stderr_tail[-300:]}"
                )
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            if isinstance(msg, dict):
                return msg

    async def _request(
        self,
        method: str,
        params: dict[str, Any],
        *,
        timeout: float = 30.0,
    ) -> dict[str, Any]:
        self.next_id += 1
        req_id = self.next_id
        await self._send({"id": req_id, "method": method, "params": params})
        deadline = time.monotonic() + timeout
        while True:
            rem = max(0.5, deadline - time.monotonic())
            try:
                msg = await self._read_message(timeout=rem)
            except asyncio.TimeoutError as exc:
                raise TimeoutError(f"ACP session/prompt 超时 (>{timeout:.0f}s)") from exc
            if msg.get("method") == "session/request_permission" and "id" in msg:
                outcome = build_permission_outcome(msg.get("params") or {}, server_name="pawwake")
                await self._send({"id": msg["id"], "result": outcome})
                continue
            if msg.get("id") == req_id:
                if "error" in msg and msg["error"]:
                    err = msg["error"]
                    raise RuntimeError(str(err.get("message") or err))
                return msg.get("result") or {}

    async def configure(self, model: str | None, thought_level: str | None) -> None:
        if not self.acp_session_id:
            return
        current = {
            str(o.get("id")): str(o.get("currentValue") or "")
            for o in self.config_options
            if isinstance(o, dict) and o.get("id")
        }
        updates: list[tuple[str, str]] = []
        if model and model != "default" and current.get("model") != model:
            updates.append(("model", model))
        if thought_level and current.get("thought_level") != thought_level:
            updates.append(("thought_level", thought_level))

        for cfg_id, value in updates:
            res = await self._request(
                "session/set_config_option",
                {"sessionId": self.acp_session_id, "configId": cfg_id, "value": value},
                timeout=15.0,
            )
            if isinstance(res.get("configOptions"), list):
                self.config_options = res["configOptions"]

    async def prompt(
        self,
        *,
        turn_id: str,
        prompt_text: str,
        images: list[dict[str, str]],
        audios: list[dict[str, str]] | None = None,
        emit: Callable[[dict[str, Any]], Awaitable[None]],
        timeout: float = 300.0,
    ) -> None:
        if not self.acp_session_id:
            raise RuntimeError("ACP session 未初始化")

        blocks: list[dict[str, Any]] = []
        if prompt_text:
            blocks.append({"type": "text", "text": prompt_text})
        for img in images or []:
            mime = str(img.get("mime_type") or "image/png")
            data = str(img.get("data") or "")
            if data:
                blocks.append({"type": "image", "mimeType": mime, "data": data})
        if audios:
            if self.supports_audio:
                for aud in audios:
                    mime = str(aud.get("mime_type") or "audio/wav")
                    data = str(aud.get("data") or "")
                    if data:
                        blocks.append({"type": "audio", "mimeType": mime, "data": data})
            else:
                logger.info("当前 AGY CLI 未声明 promptCapabilities.audio，自动降级为纯文本提示")
        if not blocks:
            blocks.append({"type": "text", "text": "继续"})

        self.next_id += 1
        req_id = self.next_id
        await self._send(
            {"id": req_id, "method": "session/prompt", "params": {"sessionId": self.acp_session_id, "prompt": blocks}}
        )

        deadline = time.monotonic() + timeout
        assistant_parts: list[str] = []
        latest_update_usage: dict[str, Any] = {}
        tool_seq = 0
        while True:
            rem = max(0.5, deadline - time.monotonic())
            try:
                msg = await self._read_message(timeout=rem)
            except asyncio.TimeoutError as exc:
                raise TimeoutError(f"ACP session/prompt 超时 (>{timeout:.0f}s)") from exc
            method = msg.get("method")

            if method == "session/request_permission" and "id" in msg:
                params = msg.get("params") or {}
                outcome = build_permission_outcome(params, server_name="pawwake")
                if outcome.get("outcome", {}).get("outcome") == "cancelled":
                    logger.warning("拦截并拒绝非白名单权限请求: %s", json.dumps(params, ensure_ascii=False)[:240])
                await self._send({"id": msg["id"], "result": outcome})
                continue

            if method == "session/update":
                params = msg.get("params") or {}
                if params.get("sessionId") != self.acp_session_id:
                    continue
                update = params.get("update") or {}
                kind = update.get("sessionUpdate")
                content = update.get("content") or {}

                if kind == "agent_thought_chunk":
                    txt = str(content.get("text") or "")
                    if txt:
                        await emit({"type": "thought", "turn_id": turn_id, "text": txt})
                elif kind == "agent_message_chunk":
                    txt = str(content.get("text") or "")
                    if txt:
                        assistant_parts.append(txt)
                        await emit({"type": "text", "turn_id": turn_id, "text": txt})
                elif kind in {"tool_call", "tool_call_update"}:
                    tool_seq += 1
                    await emit(_normalize_acp_tool_event(update, turn_id, tool_seq))
                elif kind == "usage_update" or isinstance(update.get("usage"), dict):
                    raw_u = update.get("usage") if isinstance(update.get("usage"), dict) else update
                    norm_u = normalize_acp_usage(raw_u)
                    if norm_u:
                        latest_update_usage = norm_u
                continue

            if msg.get("id") == req_id:
                if "error" in msg and msg["error"]:
                    err = msg["error"]
                    raise RuntimeError(str(err.get("message") or err))
                result = msg.get("result") or {}
                stop_reason = result.get("stopReason")
                if stop_reason not in {None, "end_turn"}:
                    raise RuntimeError(f"ACP 会话异常结束: stopReason={stop_reason}")
                final_text = "".join(assistant_parts).strip()
                if final_text:
                    self.last_assistant_hash = hash_turn_item("assistant", final_text)
                self.last_used_mono = time.monotonic()
                meta_obj = result.get("_meta") if isinstance(result.get("_meta"), dict) else {}
                raw_usage = result.get("usage") or meta_obj.get("usage") or {}
                usage_payload = normalize_acp_usage(raw_usage) or latest_update_usage
                await emit({"type": "done", "turn_id": turn_id, "usage": usage_payload})
                return

    async def close(self, grace_seconds: float = 3.0) -> None:
        proc = self.proc
        self.proc = None
        if proc is not None:
            try:
                if proc.stdin and not proc.stdin.is_closing():
                    proc.stdin.close()
            except Exception:
                pass

            if proc.returncode is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                except Exception:
                    try:
                        proc.terminate()
                    except Exception:
                        pass
                try:
                    await asyncio.wait_for(proc.wait(), timeout=grace_seconds)
                except asyncio.TimeoutError:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    except Exception:
                        try:
                            proc.kill()
                        except Exception:
                            pass
                    try:
                        await asyncio.wait_for(proc.wait(), timeout=2.0)
                    except Exception:
                        pass

        if self._stderr_task is not None and not self._stderr_task.done():
            self._stderr_task.cancel()
            try:
                await self._stderr_task
            except (asyncio.CancelledError, Exception):
                pass
        shutil.rmtree(self.work_dir, ignore_errors=True)


class SingleProcessSessionManager:
    """Enforces `Semaphore(1)` serialization and at most 1 active `agy acp` process."""

    def __init__(
        self,
        *,
        agy_bin: str,
        loopback_mcp_url: str,
        idle_ttl_seconds: float = 1800.0,
        session_factory: Callable[..., AcpSession] = AcpSession,
        secrets_to_mask: tuple[str, ...] = (),
    ) -> None:
        self.agy_bin = agy_bin
        self.loopback_mcp_url = loopback_mcp_url
        self.idle_ttl_seconds = idle_ttl_seconds
        self._session_factory = session_factory
        self._secrets_to_mask = secrets_to_mask
        self._sem = asyncio.Semaphore(1)
        self._active: AcpSession | None = None

    @property
    def active_session(self) -> AcpSession | None:
        return self._active

    def can_resume(
        self, session_id: str, system_hash: str, turn_hashes: list[str]
    ) -> bool:
        sess = self._active
        if sess is None or not sess.is_alive():
            return False
        if sess.session_id != session_id or sess.system_hash != system_hash:
            return False

        synced = sess.synced_hashes
        if turn_hashes == synced:
            return True
        if (
            sess.last_assistant_hash
            and len(turn_hashes) == len(synced) + 2
            and turn_hashes[: len(synced)] == synced
            and turn_hashes[-1] == sess.last_assistant_hash
        ):
            return True
        return False

    async def teardown_active(self, reason: str = "") -> None:
        sess = self._active
        self._active = None
        if sess is not None:
            logger.info("回收唯一 AGY ACP 子进程 (session=%s, reason=%s)", sess.session_id, reason)
            await sess.close()

    async def reap_if_idle(self) -> bool:
        if self.idle_ttl_seconds <= 0 or self._active is None:
            return False
        if self._sem.locked():
            return False
        if (time.monotonic() - self._active.last_used_mono) >= self.idle_ttl_seconds:
            async with self._sem:
                if (
                    self._active is not None
                    and (time.monotonic() - self._active.last_used_mono) >= self.idle_ttl_seconds
                ):
                    await self.teardown_active("idle_ttl")
                    return True
        return False

    async def run_turn(
        self,
        turn: dict[str, Any],
        emit: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> None:
        turn_id = str(turn.get("turn_id") or "")
        session_id = str(turn.get("session_id") or "default")
        system_hash = str(turn.get("system_hash") or "")
        turn_hashes = list(turn.get("turn_hashes") or [])
        model = str(turn.get("model") or "default")
        thought_level = str(turn.get("thought_level") or "") or None

        async with self._sem:
            try:
                if self.can_resume(session_id, system_hash, turn_hashes):
                    sess = self._active
                    sess.synced_hashes = list(turn_hashes)
                else:
                    await self.teardown_active("session_switch_or_fingerprint_change")
                    work_dir = Path(tempfile.mkdtemp(prefix="pawwake_agy_"))
                    write_workspace_files(
                        work_dir,
                        system_prompt=str(turn.get("system_prompt") or ""),
                        summary_blocks=list(turn.get("summary_blocks") or []),
                        history_turns=list(turn.get("history_turns") or []),
                        loopback_mcp_url=self.loopback_mcp_url,
                    )
                    sess = self._session_factory(
                        agy_bin=self.agy_bin,
                        session_id=session_id,
                        system_hash=system_hash,
                        turn_hashes=turn_hashes,
                        work_dir=work_dir,
                        loopback_mcp_url=self.loopback_mcp_url,
                    )
                    await sess.start()
                    self._active = sess

                await sess.configure(model=model, thought_level=thought_level)
                prompt_kwargs: dict[str, Any] = {
                    "turn_id": turn_id,
                    "prompt_text": str(turn.get("prompt_text") or ""),
                    "images": list(turn.get("images") or []),
                    "emit": emit,
                }
                audios = list(turn.get("audios") or [])
                if audios:
                    prompt_kwargs["audios"] = audios
                await sess.prompt(**prompt_kwargs)
            except Exception as exc:
                raw_err = str(exc).strip() or type(exc).__name__
                safe_msg = scrub_secrets(raw_err, *self._secrets_to_mask)[:400]
                logger.warning("AGY 回合执行失败 (turn=%s): %s", turn_id, safe_msg)
                await self.teardown_active("turn_error")
                await emit({"type": "error", "turn_id": turn_id, "error": safe_msg})
