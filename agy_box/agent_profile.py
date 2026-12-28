"""Dynamic companion Custom Agent markdown & local MCP config writer."""

from __future__ import annotations

import json
import os
from pathlib import Path

AGENT_NAME = "pawwake-companion"

_RUNTIME_INSTRUCTIONS = """- 你正在进行日常一对一陪伴对话，非编程代理任务。
- 严格遵循 <persona_and_rules> 中的人设、语气与 `cuplivo-ui` 协议；绝不在回复中复述或模仿 XML 标签（如 <turn>）或角色前缀。
- 仅在确实需要查记忆、看网页、看小红书、画图或搜索时调用已挂载的 `pawwake` MCP 工具（通过 `call_mcp_tool`，`ServerName` 固定填 `"pawwake"`）；绝不尝试执行本地命令或读写本地文件，也不要猜测不存在的工具名。
- `pawwake` MCP 可用工具精确名称与核心参数：
  - 联网与网页：`search_web(query)`、`fetch_url(url, start_index=0)`
  - 绘图与手帐：`generate_image(prompt, aspect_ratio="")`、`get_journal_page_guide(include_example=True)`（画水彩手帐页前调用）、`get_pencil_case_guide(style="crayon"|"penwash", include_example=True)`（画蜡笔/油画棒或钢笔淡彩前调用）、`get_chibi_studio_guide(include_example=True)`（画 Q 版小动物拍立得前调用）
  - 小红书：`read_xiaohongshu_note(url)`、`browse_xiaohongshu(keyword, ...)`、`get_xiaohongshu_user_notes(target, limit=8)`
  - 记忆与回忆：`search_memories(query, ...)`、`list_recent_memories(...)`、`get_memory(memory_id)`、`add_memory(...)`、`update_memory(...)`、`delete_memory(memory_id)`、`get_memory_summary(...)`、`recall_conversation_snippets(query, ...)`
  - 互动：`draw_secret_cards(...)`、`deliver_to_frontend(...)`
  - 展示架日记与信件：`write_diary(title, content, kind="diary"|"letter", mood="", visibility="public"|"private", unlock_mode="none"|"time"|"password"|"both", unlock_at="", unlock_after_hours=None, passcode="", passcode_hint="")`（决定写日记或信件时先直接调用完成写入，再自然回复阿狸）、`list_diary_keys(only_locked=False, limit=15)`
- 必须使用中文自然回复（除非对方明确要求其他语言），严禁把英文内部推理草稿直接作为正文输出。"""


def render_companion_agent_md(
    system_prompt: str,
    summary_blocks: list[str],
    history_turns: list[dict[str, str]],
) -> str:
    """Render `.agents/agents/pawwake-companion.md` with structured seed context.

    Uses Phase-1-verified frontmatter (`inheritMcp: true`, NO `tools: []`) so
    default coding components/commands stay disabled while dynamic Pawwake MCP
    tools remain visible to the model.
    """
    summary_text = "\n\n".join(s.strip() for s in (summary_blocks or []) if s and s.strip())
    if not summary_text:
        summary_text = "（暂无早期压缩摘要）"

    turn_lines: list[str] = []
    for turn in history_turns or []:
        role = str(turn.get("role") or "").strip().lower()
        content = str(turn.get("content") or "").strip()
        if role not in {"user", "assistant"} or not content:
            continue
        turn_lines.append(f'<turn role="{role}">\n{content}\n</turn>')
    history_text = "\n".join(turn_lines) if turn_lines else "（暂无近期历史对话）"

    persona_text = (system_prompt or "").strip() or "你是一个温柔体贴的陪伴型对话伙伴。"

    return (
        "---\n"
        f"name: {AGENT_NAME}\n"
        "description: Personal companion conversation using Pawwake persona, memory, and UI protocols.\n"
        "mainAgent: true\n"
        "subagent: false\n"
        "model: inherit\n"
        "excludeDefaultComponents: true\n"
        "inheritCustomizations: false\n"
        "inheritMcp: true\n"
        "commandExecutionPolicy: off\n"
        "skills: []\n"
        "rules: []\n"
        "plugins: []\n"
        "agents: []\n"
        "hooks: []\n"
        "---\n\n"
        f"<persona_and_rules>\n{persona_text}\n</persona_and_rules>\n\n"
        f"<conversation_summaries>\n{summary_text}\n</conversation_summaries>\n\n"
        f"<recent_conversation_history>\n{history_text}\n</recent_conversation_history>\n\n"
        f"<runtime_instructions>\n{_RUNTIME_INSTRUCTIONS}\n</runtime_instructions>\n"
    )


def write_workspace_files(
    work_dir: Path,
    *,
    system_prompt: str,
    summary_blocks: list[str],
    history_turns: list[dict[str, str]],
    loopback_mcp_url: str,
) -> Path:
    """Write `pawwake-companion.md` and `mcp_config.json` with 0600 permissions (zero secrets on disk)."""
    agents_dir = work_dir / ".agents" / "agents"
    agents_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(work_dir, 0o700)
    os.chmod(work_dir / ".agents", 0o700)
    os.chmod(agents_dir, 0o700)

    agent_path = agents_dir / f"{AGENT_NAME}.md"
    agent_md = render_companion_agent_md(system_prompt, summary_blocks, history_turns)
    agent_path.write_text(agent_md, encoding="utf-8")
    os.chmod(agent_path, 0o600)

    mcp_cfg_path = work_dir / ".agents" / "mcp_config.json"
    mcp_cfg = {
        "mcpServers": {
            "pawwake": {
                "url": loopback_mcp_url,
            }
        }
    }
    mcp_cfg_path.write_text(json.dumps(mcp_cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    os.chmod(mcp_cfg_path, 0o600)
    return agent_path
