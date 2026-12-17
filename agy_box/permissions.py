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


_MCP_DISPATCH_TOOLS = frozenset({"call_mcp_tool", "list_resources", "read_resource"})
_SERVER_NAME_KEYS = ("ServerName", "serverName", "server_name", "server")


def _extract_raw_input(params: dict[str, Any]) -> dict[str, Any] | None:
    if not isinstance(params, dict):
        return None
    tool_call = params.get("toolCall")
    if isinstance(tool_call, dict):
        for key in ("rawInput", "input", "arguments"):
            val = tool_call.get(key)
            if isinstance(val, dict):
                return val
    for key in ("rawInput", "input", "arguments"):
        val = params.get(key)
        if isinstance(val, dict):
            return val
    return None


def _extract_primary_tool_names(params: dict[str, Any]) -> list[str]:
    names: list[str] = []
    if not isinstance(params, dict):
        return names
    tool_call = params.get("toolCall")
    if isinstance(tool_call, dict):
        for key in ("toolName", "name"):
            val = tool_call.get(key)
            if isinstance(val, str) and val.strip():
                names.append(val.strip())
    for key in ("toolName", "name"):
        val = params.get(key)
        if isinstance(val, str) and val.strip():
            names.append(val.strip())
    return names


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
        raw_input = _extract_raw_input(params)
        if isinstance(raw_input, dict):
            for key in ("tool", "toolName", "ToolName", "name", "serverName", "ServerName", "server"):
                val = raw_input.get(key)
                if isinstance(val, str) and val.strip():
                    candidates.append(val.strip())

    for key in ("toolName", "name", "title"):
        val = params.get(key)
        if isinstance(val, str) and val.strip():
            candidates.append(val.strip())

    return candidates


def _is_mcp_tool_name(name_lower: str, server_lower: str) -> bool:
    if name_lower in _MCP_DISPATCH_TOOLS:
        return True
    if name_lower.startswith(f"mcp_{server_lower}_") or name_lower.startswith(f"mcp__{server_lower}__"):
        return True
    if name_lower.startswith(f"mcp({server_lower}/"):
        return True
    if name_lower.startswith(f"{server_lower}/") and "/" not in name_lower[len(server_lower) + 1 :]:
        return True
    return False


def is_allowed_mcp_permission(params: dict[str, Any], server_name: str = "pawwake") -> bool:
    """Return True ONLY when the requested permission belongs to `server_name` MCP tools."""
    sn = (server_name or "").strip().lower()
    if not sn or not isinstance(params, dict):
        return False

    primary_names = [n.lower().strip("`'\" ") for n in _extract_primary_tool_names(params)]
    # If an explicit primary tool name is present and it's NOT an MCP tool/dispatcher
    # (e.g. read_file / write_file / run_command), never allow it even if title mentions pawwake.
    if primary_names and not any(_is_mcp_tool_name(n, sn) for n in primary_names):
        return False

    raw_input = _extract_raw_input(params)
    target_server = ""
    if isinstance(raw_input, dict):
        for key in _SERVER_NAME_KEYS:
            val = raw_input.get(key)
            if isinstance(val, str) and val.strip():
                target_server = val.strip().lower()
                break

    # Lazy-loaded MCP tools via AGY's `call_mcp_tool` / `list_resources` / `read_resource`
    if target_server:
        if target_server != sn:
            return False
        if any(n in _MCP_DISPATCH_TOOLS for n in primary_names):
            return True
        if not primary_names:
            tool_call = params.get("toolCall") if isinstance(params.get("toolCall"), dict) else {}
            kind = str(tool_call.get("kind") or "").strip().lower()
            title = str(tool_call.get("title") or params.get("title") or "").strip().lower()
            if kind == "mcp" or any(t in title for t in _MCP_DISPATCH_TOOLS) or f"mcp({sn}/" in title or f"{sn}/" in title:
                return True

    # If this is a generic MCP dispatcher without a matching target_server, deny
    if primary_names and all(n in _MCP_DISPATCH_TOOLS for n in primary_names):
        return False

    prefixes = (f"mcp_{sn}_", f"mcp__{sn}__")
    mcp_rule_prefix = f"mcp({sn}/"
    for candidate in _extract_tool_names(params):
        lower = candidate.lower().strip("`'\" ")
        if any(lower.startswith(p) for p in prefixes):
            return True
        if mcp_rule_prefix in lower:
            return True
        if lower.startswith(f"{sn}/") and len(lower) > len(sn) + 1 and "/" not in lower[len(sn) + 1 :]:
            return True
        # Handle titles like "Call mcp_pawwake_search_memories(...)"
        for token in lower.replace("(", " ").replace(")", " ").split():
            if any(token.startswith(p) for p in prefixes):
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
