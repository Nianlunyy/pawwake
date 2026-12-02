"""CLI safety policy verification, runtime ACP permission whitelist, and secret scrubbing."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

REQUIRED_DENY_RULES: tuple[str, ...] = (
    "write_file(*)",
    "command(*)",
    "unsandboxed(*)",
    "execute_url(*)",
)
ALLOWED_PERMISSION_MODES = frozenset({"strict", "request-review"})


class SecurityPolicyError(RuntimeError):
    """Raised when official CLI permission guardrails are missing."""


def default_cli_settings_path() -> Path:
    """Return `~/.gemini/antigravity-cli/settings.json` for the current user."""
    home = os.environ.get("HOME") or str(Path.home())
    return Path(home) / ".gemini" / "antigravity-cli" / "settings.json"


def verify_cli_settings(settings_path: Path | str | None = None) -> dict:
    """Verify official `agy` CLI settings enforce strict deny rules before launch."""
    path = Path(settings_path) if settings_path else default_cli_settings_path()
    try:
        raw = path.read_text(encoding="utf-8-sig")
        data = json.loads(raw)
    except (OSError, ValueError) as exc:
        raise SecurityPolicyError(
            f"AGY CLI 安全配置文件缺失或损坏 ({path}): {exc}"
        ) from exc

    if not isinstance(data, dict):
        raise SecurityPolicyError(f"AGY CLI 安全配置格式无效: {path}")

    mode = str(data.get("toolPermission") or "request-review").strip().lower()
    if mode not in ALLOWED_PERMISSION_MODES:
        raise SecurityPolicyError(
            f"AGY toolPermission 必须为 strict 或 request-review，当前为: {mode!r}"
        )

    permissions = data.get("permissions")
    denied = permissions.get("deny") if isinstance(permissions, dict) else None
    if not isinstance(denied, list):
        raise SecurityPolicyError("AGY CLI 缺少 permissions.deny 规则列表")

    denied_set = {str(item).strip() for item in denied}
    missing = [rule for rule in REQUIRED_DENY_RULES if rule not in denied_set]
    if missing:
        raise SecurityPolicyError(
            f"AGY CLI 缺少必要禁写/禁执行规则: {', '.join(missing)}"
        )
    return data


def _extract_tool_names(params: dict[str, Any]) -> list[str]:
    candidates: list[str] = []
    if not isinstance(params, dict):
        return candidates

    tool_call = params.get("toolCall")
    if isinstance(tool_call, dict):
        for key in ("toolName", "name", "title", "kind"):
            val = tool_call.get(key)
            if isinstance(val, str) and val.strip():
                candidates.append(val.strip())
        raw_input = tool_call.get("rawInput")
        if isinstance(raw_input, dict):
            for key in ("tool", "toolName", "name", "serverName", "server"):
                val = raw_input.get(key)
                if isinstance(val, str) and val.strip():
                    candidates.append(val.strip())

    for key in ("toolName", "name", "title"):
        val = params.get(key)
        if isinstance(val, str) and val.strip():
            candidates.append(val.strip())

    return candidates


def is_allowed_mcp_permission(params: dict[str, Any], server_name: str = "pawwake") -> bool:
    """Return True ONLY when the requested permission belongs to `mcp_<server_name>_*`."""
    prefix = f"mcp_{server_name}_".lower()
    for candidate in _extract_tool_names(params):
        lower = candidate.lower().strip("`'\" ")
        if lower.startswith(prefix):
            return True
        # Handle titles like "Call mcp_pawwake_search_memories(...)"
        for token in lower.replace("(", " ").replace(")", " ").split():
            if token.startswith(prefix):
                return True
    return False


def build_permission_outcome(params: dict[str, Any], server_name: str = "pawwake") -> dict:
    """Whitelist `session/request_permission`: allow only Pawwake MCP tools, cancel all else."""
    if not is_allowed_mcp_permission(params, server_name=server_name):
        return {"outcome": {"outcome": "cancelled"}}

    options = params.get("options") if isinstance(params, dict) else None
    if not isinstance(options, list):
        return {"outcome": {"outcome": "cancelled"}}

    preferred_kinds = ("allow_once", "allow_always")
    for kind in preferred_kinds:
        for opt in options:
            if isinstance(opt, dict) and str(opt.get("kind") or "").lower() == kind:
                opt_id = opt.get("optionId") or opt.get("id")
                if isinstance(opt_id, str) and opt_id:
                    return {"outcome": {"outcome": "selected", "optionId": opt_id}}

    for opt in options:
        if isinstance(opt, dict):
            kind = str(opt.get("kind") or "").lower()
            opt_id = opt.get("optionId") or opt.get("id")
            if kind.startswith("allow") and isinstance(opt_id, str) and opt_id:
                return {"outcome": {"outcome": "selected", "optionId": opt_id}}

    return {"outcome": {"outcome": "cancelled"}}


def scrub_secrets(text: str, *secrets_to_mask: str) -> str:
    """Redact configured secrets from exception or log text."""
    result = str(text or "")
    for secret in secrets_to_mask:
        if secret and len(secret) >= 4:
            result = result.replace(secret, "***")
    return result
