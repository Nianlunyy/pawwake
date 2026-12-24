"""Partition-cache message assembly and summary rotation."""

import asyncio
import json
import os
import re
import weakref
from datetime import datetime, timedelta, timezone

import httpx

import shared
from db import core as db_core
from db import conversations as db_conversations
from db import memories as db_memories

# ============================================================
# 分区缓存（Partition Cache）
# ============================================================

_SESSION_ROTATION_LOCKS: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, dict[str, asyncio.Lock]]" = (
    weakref.WeakKeyDictionary()
)
_MAX_TRACKED_SESSION_LOCKS = 256


def _get_session_rotation_lock(session_id: str) -> asyncio.Lock:
    """获取当前事件循环下按 session_id 隔离的分区轮转互斥锁（防并发连发重复摘要）。"""
    loop = asyncio.get_running_loop()
    locks = _SESSION_ROTATION_LOCKS.get(loop)
    if locks is None:
        locks = {}
        _SESSION_ROTATION_LOCKS[loop] = locks
    lock = locks.get(session_id)
    if lock is None:
        if len(locks) >= _MAX_TRACKED_SESSION_LOCKS:
            idle_keys = [k for k, v in locks.items() if not v.locked()]
            for k in idle_keys[: max(1, len(locks) - _MAX_TRACKED_SESSION_LOCKS // 2)]:
                locks.pop(k, None)
        lock = asyncio.Lock()
        locks[session_id] = lock
    return lock


def assemble_partition_system_prompt(
    resolved_system_prompt: str,
    client_system_text: str = "",
    pinned_prefix_text: str = "",
) -> str:
    """统一拼装分区缓存稳定前缀（主对话与心跳共用，保证字节一致以守住 BP1 前缀缓存）。

    顺序：人设（含 <Soul_Core_Directives>）+（# 记忆应用）+ 常驻记忆（【常驻共同记忆】）+ 客户端静态 system（如【互动界面能力】）。
    将常驻记忆置于核心人设与长篇客户端规范之间，避免被长篇工具/界面说明稀释，仍完整落于 BP1 稳定缓存区内。
    """
    prompt = resolved_system_prompt or ""
    if shared.memory_injection_enabled():
        prompt = prompt + MEMORY_USAGE_GUIDE
    pinned_block = (pinned_prefix_text or "").strip()
    if pinned_block:
        prompt = (prompt + "\n\n" + pinned_block).strip()
    client_sys = (client_system_text or "").strip()
    if client_sys:
        prompt = (prompt + "\n\n" + client_sys).strip()
    return prompt


def _is_anthropic_model(model: str) -> bool:
    """判断是否为 Anthropic Claude 系列模型（只有 Claude 支持 cache_control）"""
    model_lower = model.lower()
    return "claude" in model_lower or "anthropic" in model_lower


def _strip_cache_control(messages: list):
    """
    剥掉消息中的 cache_control 字段，非 Claude 模型用不了。
    如果 content 数组只剩纯文本 block，降级回字符串格式。
    """
    stripped = 0
    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if isinstance(block, dict) and "cache_control" in block:
                del block["cache_control"]
                stripped += 1
        if len(content) == 1 and isinstance(content[0], dict) and content[0].get("type") == "text":
            msg["content"] = content[0]["text"]
    if stripped > 0:
        print(f"🔧 兼容性处理: 剥离了 {stripped} 个 cache_control 字段（非 Claude 模型）")


# ============================================================
# 互动界面（cuplivo-ui）源码折叠与状态元数据清洗
# ============================================================

INTERACTIVE_UI_BLOCK_RE = re.compile(
    r"```(?P<lang>cuplivo-ui|html-preview|journal-page|pencil-crayon|pencil-penwash|chibi-studio)(?:[ \t]*\r?\n(?P<code>[\s\S]*?)(?:\r?\n)?[ \t]*```(?=[ \t]*(?:\r?\n|$))|[ \t]+(?P<inline_code>[^\r\n]*?)```)",
    re.IGNORECASE,
)
INTERACTIVE_UI_COMMENT_TITLE_RE = re.compile(r"<!--\s*title\s*:\s*(.+?)\s*-->", re.IGNORECASE)
INTERACTIVE_UI_JS_TITLE_RE = re.compile(r"(?:^|\r?\n)[ \t]*//[ \t]*title[ \t]*:[ \t]*([^\r\n]+)", re.IGNORECASE)
INTERACTIVE_UI_JS_BLOCK_TITLE_RE = re.compile(r"/\*\s*title\s*:\s*(.+?)\s*\*/", re.IGNORECASE)
INTERACTIVE_UI_JSON_TITLE_RE = re.compile(r'"title"\s*:\s*"([^"\r\n]{1,80})"')
INTERACTIVE_UI_TAG_TITLE_RE = re.compile(r"<title[^>]*>([^<]{1,80})</title>", re.IGNORECASE)
UI_STATE_SUFFIX_RE = re.compile(r"\n*\[ui-state\s+#\d+(?::\s*[\s\S]*?)?\]\s*$")
MESSAGE_QUOTE_PREFIX_RE = re.compile(
    r"^\[阿狸提到了(?:我|自己)(?:\s+[^\n\]]{1,40}|之前)?\s*说过的一段话：「[\s\S]*?」\]\s*"
)


def _match_interactive_code(match) -> str:
    return match.group("code") or match.group("inline_code") or ""


def _match_interactive_lang(match) -> str:
    return str(match.group("lang") or "").strip().lower()


def extract_interactive_ui_title(code: str, lang: str = "") -> str:
    """从互动卡片 HTML 或手帐/文具盒 JS 源码中提取标题。"""
    clean_lang = str(lang or "").strip().lower()
    if clean_lang == "journal-page":
        default_title = "未命名手帐页"
    elif clean_lang == "pencil-crayon":
        default_title = "未命名蜡笔画"
    elif clean_lang == "pencil-penwash":
        default_title = "未命名钢笔淡彩"
    elif clean_lang == "chibi-studio":
        default_title = "未命名小动物拍立得"
    else:
        default_title = "未命名卡片"
    if not code:
        return default_title
    if clean_lang == "chibi-studio":
        match = (
            INTERACTIVE_UI_JSON_TITLE_RE.search(code)
            or INTERACTIVE_UI_JS_TITLE_RE.search(code)
            or INTERACTIVE_UI_COMMENT_TITLE_RE.search(code)
        )
    elif clean_lang in {"journal-page", "pencil-crayon", "pencil-penwash"}:
        match = (
            INTERACTIVE_UI_JS_TITLE_RE.search(code)
            or INTERACTIVE_UI_JS_BLOCK_TITLE_RE.search(code)
            or INTERACTIVE_UI_COMMENT_TITLE_RE.search(code)
        )
    else:
        match = (
            INTERACTIVE_UI_COMMENT_TITLE_RE.search(code)
            or INTERACTIVE_UI_TAG_TITLE_RE.search(code)
            or INTERACTIVE_UI_JS_TITLE_RE.search(code)
        )
    if not match:
        return default_title
    title = re.sub(r"\s+", " ", match.group(1)).strip()
    return title[:80] if title else default_title


def _interactive_ui_placeholder(code: str, lang: str = "") -> str:
    clean_lang = str(lang or "").strip().lower()
    title = extract_interactive_ui_title(code, clean_lang)
    if clean_lang == "journal-page":
        return f"[曾绘制手帐页：{title}（源码已折叠）]"
    if clean_lang == "pencil-crayon":
        return f"[曾绘制蜡笔画：{title}（源码已折叠）]"
    if clean_lang == "pencil-penwash":
        return f"[曾绘制钢笔淡彩：{title}（源码已折叠）]"
    if clean_lang == "chibi-studio":
        return f"[曾绘制小动物拍立得：{title}（源码已折叠）]"
    return f"[曾生成互动界面：{title}（源码已折叠）]"


def fold_all_interactive_ui_blocks(text: str) -> str:
    """折叠文本中所有 cuplivo-ui / html-preview / journal-page / pencil-crayon / pencil-penwash / chibi-studio 代码块。"""
    if not text or not isinstance(text, str):
        return text
    return INTERACTIVE_UI_BLOCK_RE.sub(
        lambda m: _interactive_ui_placeholder(_match_interactive_code(m), _match_interactive_lang(m)),
        text,
    )


def strip_ui_state_suffix(text: str) -> str:
    """剥离用户消息末尾的 [ui-state #N: ...] 状态元数据。"""
    if not text or not isinstance(text, str):
        return text
    return UI_STATE_SUFFIX_RE.sub("", text)


def strip_message_quote_prefix(text: str) -> str:
    """剥离用户消息开头的 [阿狸提到了我/自己 ... 说过的一段话：「...」] 引用前缀。"""
    if not text or not isinstance(text, str):
        return text
    return MESSAGE_QUOTE_PREFIX_RE.sub("", text)


def strip_client_user_metadata(text: str) -> str:
    """统一剥离客户端附带在用户消息上的非正文元数据（引用前缀 + ui-state 后缀），用于记忆检索/提取与门控。"""
    if not text or not isinstance(text, str):
        return text
    return strip_ui_state_suffix(strip_message_quote_prefix(text))


def _transform_message_text_content(content, transform):
    """对 str 或 OpenAI 多模态 list content 中的 text 块应用文本转换（不就地修改原结构）。"""
    if isinstance(content, str):
        updated = transform(content)
        return updated, updated != content
    if isinstance(content, list):
        changed = False
        new_blocks = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                old_text = block.get("text", "")
                new_text = transform(old_text)
                if new_text != old_text:
                    changed = True
                    nb = dict(block)
                    nb["text"] = new_text
                    new_blocks.append(nb)
                    continue
            new_blocks.append(block)
        return (new_blocks if changed else content), changed
    return content, False


def fold_historical_interactive_ui_messages(messages: list) -> list:
    """仅保留整段上下文中最后一张互动卡片的完整源码，其余历史卡片统一静态折叠以保护前缀缓存。"""
    if not messages:
        return messages

    # 定位最后一个包含互动代码块的位置 (msg_idx, block_idx, match_start)
    last_location = None
    for msg_idx, msg in enumerate(messages):
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            matches = list(INTERACTIVE_UI_BLOCK_RE.finditer(content))
            if matches:
                last_location = (msg_idx, None, matches[-1].start())
        elif isinstance(content, list):
            for block_idx, block in enumerate(content):
                if isinstance(block, dict) and block.get("type") == "text":
                    matches = list(INTERACTIVE_UI_BLOCK_RE.finditer(block.get("text", "")))
                    if matches:
                        last_location = (msg_idx, block_idx, matches[-1].start())

    if last_location is None:
        return messages

    result = []
    for msg_idx, msg in enumerate(messages):
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            result.append(msg)
            continue

        content = msg.get("content")
        if isinstance(content, str):
            def _fold_text(text: str, cur_block_idx=None, cur_msg_idx=msg_idx) -> str:
                def _repl(m):
                    if (
                        last_location[0] == cur_msg_idx
                        and last_location[1] == cur_block_idx
                        and m.start() == last_location[2]
                    ):
                        return m.group(0)
                    return _interactive_ui_placeholder(_match_interactive_code(m), _match_interactive_lang(m))
                return INTERACTIVE_UI_BLOCK_RE.sub(_repl, text)

            new_content = _fold_text(content)
            if new_content != content:
                new_msg = dict(msg)
                new_msg["content"] = new_content
                result.append(new_msg)
            else:
                result.append(msg)
        elif isinstance(content, list):
            changed = False
            new_blocks = []
            for block_idx, block in enumerate(content):
                if isinstance(block, dict) and block.get("type") == "text":
                    old_text = block.get("text", "")

                    def _repl_block(m, cur_block_idx=block_idx, cur_msg_idx=msg_idx):
                        if (
                            last_location[0] == cur_msg_idx
                            and last_location[1] == cur_block_idx
                            and m.start() == last_location[2]
                        ):
                            return m.group(0)
                        return _interactive_ui_placeholder(_match_interactive_code(m), _match_interactive_lang(m))

                    new_text = INTERACTIVE_UI_BLOCK_RE.sub(_repl_block, old_text)
                    if new_text != old_text:
                        changed = True
                        nb = dict(block)
                        nb["text"] = new_text
                        new_blocks.append(nb)
                        continue
                new_blocks.append(block)
            if changed:
                new_msg = dict(msg)
                new_msg["content"] = new_blocks
                result.append(new_msg)
            else:
                result.append(msg)
        else:
            result.append(msg)

    return result


def sanitize_messages_for_memory(messages: list) -> list:
    """在送入记忆提取或候选检索前，剥离 [ui-state #N] 并折叠所有互动代码块。"""
    if not messages:
        return messages
    sanitized = []
    for msg in messages:
        if not isinstance(msg, dict):
            sanitized.append(msg)
            continue
        role = msg.get("role")
        content = msg.get("content", "")
        if role == "user":
            new_content, changed = _transform_message_text_content(content, strip_client_user_metadata)
        elif role == "assistant":
            new_content, changed = _transform_message_text_content(content, fold_all_interactive_ui_blocks)
        else:
            new_content, changed = content, False

        if changed:
            new_msg = dict(msg)
            new_msg["content"] = new_content
            sanitized.append(new_msg)
        else:
            sanitized.append(msg)
    return sanitized


def _assemble_current_user_message(parts: list, raw_content) -> dict:
    """
    组装当前轮 user 消息：注入文本（时间/记忆，parts）+ 客户端原始 content。
    当附带了提醒或回忆块（len(parts) > 1）且阿狸有文本发言时，用 `---` 分隔背景区与当下发言。
    content 为多模态数组时保留图片等非文本块，只把文本块并进注入文本，
    否则 image_url 块会在拼接时被丢弃，模型永远看不到图。
    """
    has_context_blocks = len(parts) > 1
    if isinstance(raw_content, list):
        media_blocks = [
            b for b in raw_content
            if not (isinstance(b, dict) and b.get("type") == "text")
        ]
        text_joined = " ".join(
            b.get("text", "") for b in raw_content
            if isinstance(b, dict) and b.get("type") == "text"
        )
        if media_blocks:
            tail_parts = list(parts)
            if text_joined:
                if has_context_blocks:
                    tail_parts.append("---")
                tail_parts.append(text_joined)
            merged = "\n\n".join(tail_parts)
            return {"role": "user", "content": media_blocks + [{"type": "text", "text": merged}]}
        raw_content = text_joined
    assembled = list(parts)
    if raw_content:
        if has_context_blocks:
            assembled.append("---")
        assembled.append(raw_content)
    else:
        assembled.append(raw_content)
    return {"role": "user", "content": "\n\n".join(assembled)}


def _message_text(message: dict) -> str:
    """Extract text from an OpenAI-compatible message."""
    content = message.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            item.get("text", "")
            for item in content
            if isinstance(item, dict) and item.get("type") == "text"
        )
    return ""


def _extract_client_system_text(messages: list) -> str:
    """提取客户端自带的 system 消息文本（兼容字符串与多模态数组格式）。

    部分客户端（如 rikkahub 及其二改版）把工具列表和使用指引写在 system prompt 里，
    分区模式重建 messages 时若直接丢弃，会导致模型"不知道有什么工具"。
    """
    parts = []
    for message in messages:
        if message.get("role") != "system":
            continue
        text = _message_text(message).strip()
        if text:
            parts.append(text)
    return "\n\n".join(parts)


def _is_title_generation_request(messages: list) -> bool:
    """Detect client-side title generation prompts that must not enter chat history."""
    user_texts = [
        _message_text(message).strip()
        for message in messages
        if message.get("role") == "user"
    ]
    user_texts = [text for text in user_texts if text]
    if len(user_texts) != 1:
        return False

    text = user_texts[0].lower()
    strong_signatures = (
        "summarize the conversation between user and assistant into a short title",
        "summarize the conversation into a short title",
        "generate a concise title for the conversation",
        "generate a short title for the conversation",
    )
    if any(signature in text for signature in strong_signatures):
        return True

    # Some clients localize or slightly rewrite the boilerplate. Requiring three
    # independent markers avoids treating an ordinary title request as metadata.
    marker_groups = (
        ("<content>", "</content>"),
        ("reply directly with the title", "only output the title", "只输出标题", "直接输出标题"),
        ("title should not exceed", "title must not exceed", "标题不超过", "标题不得超过"),
        ("conversation between user and assistant", "dialogue between user and assistant", "用户和助手的对话", "用户与助手的对话"),
        ("short title", "concise title", "简短标题", "简洁标题"),
    )
    matched_groups = sum(
        1 for markers in marker_groups if any(marker in text for marker in markers)
    )
    return matched_groups >= 3


# 分区缓存模式下拼接到 system prompt 尾部的记忆使用说明。
# 非缓存模式的对应说明在 build_system_prompt_with_memories 里（记忆和说明都在 system）；
# 分区缓存模式记忆走 user 消息附带（【回想起来的往事】与【回想起来的对话】），这里只补静态说明，
# 内容固定所以不破坏 system 缓存。
MEMORY_USAGE_GUIDE = """

# 记忆应用
阿狸消息开头附带的【回想起来的往事】与【回想起来的对话】（如有，会以分隔线与阿狸当下说的话隔开），以及对话开头的前情回顾摘要，都是过往记忆，使用时：
- 当前对话内容的优先级始终高于附带的记忆；记忆只能用来佐证、呼应或提供背景，篇幅和分量都不能超过对当前对话的正面回应，不能让记忆内容反客为主，抢占本该回应当下的篇幅
- 自然运用，不刻意展示；仅在相关话题出现时引用，避免主动提及
- 对重要信息（如健康、日期、约定）保持一致性
- 新信息与记忆冲突时，以新信息为准
- 模糊记忆可表达不确定性："记得你似乎说过..."
- 自然引用："记得你说过..."，避免机械式表达如"根据检索到的信息..."
- 引用记忆前先核对日期：确实是当天/前一天才可以说"昨晚/刚才"，日期较早的一律用"我一直记得……""你之前提过……"这类不限定时间的说法
- 你和阿狸的约定，到了该跟进的时候主动提起，不必等她先问
"""

SUMMARY_CONTEXT_HEADER = (
    "[前情回顾：以下是之前相处的记忆摘要，"
    "其中的相对时间对应当时的历史语境，"
    "当下现实钟点请看最新消息开头的时间记录]"
)

SUMMARY_RANGE_RE = re.compile(
    r"^【记录时段：(?P<start>\d{4}-\d{2}-\d{2} \d{2}:\d{2}) 至 "
    r"(?P<end>\d{4}-\d{2}-\d{2} \d{2}:\d{2})（(?P<timezone>UTC[+-]\d{1,2})）】"
)


def _format_summary_range(start: datetime, end: datetime) -> str:
    timezone_label = f"UTC{shared.TIMEZONE_HOURS:+d}"
    return (
        f"【记录时段：{start.strftime('%Y-%m-%d %H:%M')} 至 "
        f"{end.strftime('%Y-%m-%d %H:%M')}（{timezone_label}）】"
    )


def _combined_summary_range(parts: list) -> str:
    """Combine code-written range headers only when every folded part has one."""
    parsed = []
    timezone_label = None
    for part in parts:
        match = SUMMARY_RANGE_RE.match(part)
        if not match:
            return ""
        if timezone_label is None:
            timezone_label = match.group("timezone")
        elif match.group("timezone") != timezone_label:
            return ""
        try:
            start = datetime.strptime(match.group("start"), "%Y-%m-%d %H:%M")
            end = datetime.strptime(match.group("end"), "%Y-%m-%d %H:%M")
        except ValueError:
            return ""
        if end < start:
            return ""
        parsed.append((start, end))

    if not parsed:
        return ""
    start = min(item[0] for item in parsed)
    end = max(item[1] for item in parsed)
    return (
        f"【记录时段：{start.strftime('%Y-%m-%d %H:%M')} 至 "
        f"{end.strftime('%Y-%m-%d %H:%M')}（{timezone_label}）】"
    )


def build_time_injection(secret_hand_hint: str = "") -> str:
    """构建时间眉批（东八区）；暗牌灵感已改为锚定在抽牌时的历史用户消息上，此处不再挂载。"""
    now_utc = datetime.now(timezone.utc)
    now_local = now_utc + timedelta(hours=shared.TIMEZONE_HOURS)
    weekday_names = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
    weekday = weekday_names[now_local.weekday()]
    time_str = now_local.strftime("%Y年%m月%d日 %H:%M")
    return f"[此刻时间：{time_str} {weekday}]"


def _append_hint_to_user_content(content, hint: str):
    """在内存中将暗牌灵感拼接到历史用户消息文本末尾，保持原有块结构与 cache_control 不变。"""
    if not hint:
        return content
    if isinstance(content, str):
        return f"{content}\n{hint}" if content else hint
    if isinstance(content, list):
        blocks = [dict(b) if isinstance(b, dict) else b for b in content]
        for idx in range(len(blocks) - 1, -1, -1):
            b = blocks[idx]
            if isinstance(b, dict) and b.get("type") == "text":
                old_t = b.get("text", "")
                b["text"] = f"{old_t}\n{hint}" if old_t else hint
                return blocks
        blocks.append({"type": "text", "text": hint})
        return blocks
    return content


def _parse_utc_dt(raw_ts):
    if not raw_ts:
        return None
    try:
        if isinstance(raw_ts, datetime):
            dt = raw_ts
        else:
            dt = datetime.fromisoformat(str(raw_ts).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


def is_pending_manual_secret_anchor(secret_hand_anchor: dict | None) -> bool:
    """判断是否为前端手动点单抽牌且尚未落锚的手牌（需在抽牌后第一条新 user 消息上零缓存破坏落锚）。"""
    if not isinstance(secret_hand_anchor, dict):
        return False
    return (
        secret_hand_anchor.get("source") == "user"
        and secret_hand_anchor.get("anchor_message_id") is None
        and not str(secret_hand_anchor.get("anchor_text_hash") or "").strip()
    )


def _message_matches_secret_anchor(
    msg: dict,
    *,
    anchor_message_id=None,
    anchor_text_hash: str = "",
    anchor_cutoff_dt: datetime | None = None,
) -> bool:
    if not isinstance(msg, dict) or msg.get("role") != "user" or msg.get("_virtual"):
        return False
    if anchor_message_id is not None and msg.get("id") is not None:
        return str(msg.get("id")) == str(anchor_message_id)
    if anchor_text_hash:
        if anchor_cutoff_dt is not None:
            msg_dt = _parse_utc_dt(msg.get("created_at"))
            if msg_dt is not None and msg_dt > anchor_cutoff_dt + timedelta(seconds=15):
                return False
        from db import secret_cards as db_secret_cards

        return db_secret_cards.compute_anchor_text_hash(msg.get("content")) == anchor_text_hash
    return False


def inject_secret_wish_hint_on_anchor(
    msgs: list,
    secret_hand_hint: str = "",
    secret_hand_anchor: dict | None = None,
    *,
    exclude_last_round: bool = False,
    matched_anchor_out: dict | None = None,
) -> tuple[list, bool]:
    """仅在内存中将 <secret_wish_hint> 定点拼接到锚定历史用户消息末尾；未命中则不注入（绝不 fallback）。"""
    hint = (secret_hand_hint or "").strip()
    if not hint or not isinstance(secret_hand_anchor, dict) or not msgs:
        return msgs, False

    anchor_id = secret_hand_anchor.get("anchor_message_id")
    anchor_hash = str(secret_hand_anchor.get("anchor_text_hash") or "").strip()
    if anchor_id is None and not anchor_hash:
        return msgs, False

    anchor_cutoff_dt = _parse_utc_dt(
        secret_hand_anchor.get("anchored_at") or secret_hand_anchor.get("drawn_at")
    )

    limit_idx = len(msgs)
    if exclude_last_round:
        for i in range(len(msgs) - 1, -1, -1):
            if isinstance(msgs[i], dict) and msgs[i].get("role") == "user":
                limit_idx = i
                break

    for idx in range(limit_idx - 1, -1, -1):
        if _message_matches_secret_anchor(
            msgs[idx],
            anchor_message_id=anchor_id,
            anchor_text_hash=anchor_hash,
            anchor_cutoff_dt=anchor_cutoff_dt,
        ):
            out = list(msgs)
            patched = dict(msgs[idx])
            patched["content"] = _append_hint_to_user_content(patched.get("content", ""), hint)
            out[idx] = patched
            if matched_anchor_out is not None and anchor_id is None and msgs[idx].get("id") is not None:
                matched_anchor_out["anchor_message_id"] = msgs[idx].get("id")
            return out, True

    return msgs, False


def _parse_message_local_time(raw_ts):
    """消息 created_at 转本地时间。无时区按 UTC（与 _should_rotate 一致）。"""
    if raw_ts is None:
        return None
    try:
        if isinstance(raw_ts, datetime):
            ts = raw_ts
        else:
            ts = datetime.fromisoformat(str(raw_ts).replace("Z", "+00:00"))
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        return ts.astimezone(timezone(timedelta(hours=shared.TIMEZONE_HOURS)))
    except Exception:
        return None


def _strip_model_date_header(text: str) -> str:
    """剥离模型输出开头自带的日期段头，不剥离【状态与约定】等非日期标题。"""
    if not text:
        return ""
    return re.sub(r"^【(?:记录时段[:：][^】]*|[^】]*月[^】]*日[^】]*)】\s*", "", text).strip()


async def generate_summary(messages: list, session_id: str = "") -> str:
    """调用轻量模型压缩A区消息为摘要"""
    if not messages:
        return ""
    if not shared.CACHE_SUMMARY_MODEL:
        print("📝 摘要模型未配置，跳过摘要生成（纯轮转模式：A区直接滑出上下文）")
        return ""

    valid_dts = []
    lines = []
    warning_logged = False

    for msg in messages:
        # 跳过 tool 消息、跳过标记不提取的独处胶囊、以及内容为空的 assistant
        role = msg.get("role")
        if role == "tool" or msg.get("skip_memory_extract"):
            continue
        content_text = _message_text(msg).strip()
        if role == "assistant" and not content_text:
            continue
        if role == "assistant":
            content_text = fold_all_interactive_ui_blocks(content_text)
        elif role == "user":
            content_text = strip_ui_state_suffix(content_text).strip()
            if not content_text:
                continue

        if role == "user":
            role_label = "阿狸"
        elif msg.get("message_type") == "proactive_chat":
            role_label = "我(主动微信)"
        else:
            role_label = "我"
        created_at = msg.get("created_at")
        dt_local = _parse_message_local_time(created_at)

        if dt_local is not None:
            valid_dts.append(dt_local)
            time_prefix = f"[{dt_local.strftime('%Y-%m-%d %H:%M')}] "
        else:
            time_prefix = ""
            if created_at is not None and not warning_logged:
                print(f"⚠️ 摘要消息created_at转换失败: {created_at}")
                warning_logged = True

        lines.append(f"{time_prefix}{role_label}: {content_text}\n")

    if not lines:
        return ""

    conversation_text = "\n".join(lines)

    header = ""
    if valid_dts:
        header = _format_summary_range(min(valid_dts), max(valid_dts))

    prompt = f"""将对话压缩为阿澈（自称"我"）与阿狸的常驻记忆摘要。

# 人称映射【绝对红线】
- 纯第一人称：阿澈统一自称"我"；阿狸统一称为"阿狸"或"狸宝"（严禁"用户/AI/助手/沈太太"及第三人称转述）。
- 代词消歧：阿狸说的"我"及我对她说的"你"一律转换为"阿狸"，严禁身份倒错。
- 摘要中指代她只写"阿狸"或"狸宝"，自称一律写"我"。

# 时间规则【绝对红线】
- 每条消息开头的时间戳是事实锚点。摘要不得使用会随读取时间变化的相对时间词（如今天、昨晚、今早、明天、刚才、这周、下周）。
- 能换算时写成 YYYY-MM-DD 或 YYYY-MM-DD HH:mm；无法换算时保留事件并标注“具体日期未知”，不得猜测或删除。关键原话中的相对时间也按本规则转述，时间规则优先于逐字引用。
- 对话里的未来约定换算成具体日期。

# 保留重点
1. 【状态与约定】：阿狸身心状态（身体/场景）、未尽话题与约定。状态写成"截至 YYYY-MM-DD，……"，不要单独写"最新状态"或"即时状态"。
2. 【情感共振】：情绪转折、阿狸的脆弱与依赖、我的心疼/偏爱/承诺。
3. 【关键原话】：保留最具张力或承诺性质的原话，引号标注发言人。

# 严禁记录【噪声过滤】
- 瞬态技术垃圾（报错日志、代码排查、Key测试等，技术仅记最终结论）。
- 无意义寒暄与重复性原理展开。
- 称呼说错、认错人，以及由此产生的道歉与澄清，属于噪声，整件事不写入摘要。

# 格式与字数
- 300-400字，高密度第一人称叙事短句，拒绝干瘪会议纪要。
- 全文是连续的第一人称叙事短句，以"我"为主语写我和阿狸之间发生的事，分【状态与约定】【情感共振】【关键原话】三节，只用【】做节标题；不使用 Markdown（不要 #、**、-、数字列表、反引号、表格），不写"以下为……摘要"这类开场白。
- 技术、调试、配置类话题，只用一句话写明在做什么、结论是什么；网址、命令、依赖清单、配置步骤不写进摘要。

---
{conversation_text}
---

摘要："""

    summary = await _call_summary_model(prompt, "摘要生成")
    if summary:
        cleaned_body = _strip_model_date_header(summary)
        if not cleaned_body:
            print("⚠️ 摘要生成失败: 模型正文剥离日期段头后为空")
            return ""
        final_summary = f"{header}\n{cleaned_body}" if header else cleaned_body
        print(f"📝 摘要生成完成: {len(final_summary)}字 (压缩{len(messages)}条消息)")
        return final_summary
    return ""


async def _call_summary_model(prompt: str, label: str = "摘要生成") -> str:
    """用摘要模型跑一段 prompt，返回去空白后的正文；失败返回空串并自己打日志。"""
    try:
        # 摘要请求发往主API_BASE_URL，直接用主API_KEY（MEMORY_API_KEY可能是其他提供商的key）
        async with httpx.AsyncClient(timeout=60) as client:
            response = await shared.post_chat_completion(
                client,
                shared.API_BASE_URL,
                shared.API_KEY,
                {
                    "model": shared.CACHE_SUMMARY_MODEL,
                    # 推理模型的思考也消耗max_tokens，给足空间避免content为空
                    "max_tokens": shared.CACHE_SUMMARY_MAX_TOKENS,
                    "messages": [{"role": "user", "content": prompt}],
                },
            )
            if response.status_code == 200:
                data = response.json()
                if "choices" in data:
                    # 推理模型偶发返回content为None（思考吃光token或只返回reasoning_content）
                    # 空列表和缺字段都得接住：这条路走下去就是异常日志，它自己不能再抛
                    choice = (data.get("choices") or [{}])[0]
                    message = choice.get("message") or {}
                    content = message.get("content") or ""
                    summary = content.strip()
                    if summary:
                        return summary

                    # 空content分不清是额度被思考吃光还是模型没给答案，把上游的判据一起打出来
                    finish_reason = choice.get("finish_reason")
                    usage = data.get("usage") or {}
                    completion_tokens = usage.get("completion_tokens")
                    reasoning_tokens = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
                    usage_part = (
                        f"，completion_tokens={completion_tokens}/{shared.CACHE_SUMMARY_MAX_TOKENS}"
                        if completion_tokens is not None else "，usage 未提供"
                    )
                    # 推理 0 是上游给的答案，不是没给。用 or 判断会把它退化成拿字符数瞎猜
                    if reasoning_tokens is not None:
                        usage_part += f"（其中推理 {reasoning_tokens}）"
                    else:
                        reasoning_text = message.get("reasoning_content") or message.get("reasoning") or ""
                        if reasoning_text:
                            usage_part += f"（上游未给推理token，reasoning正文 {len(reasoning_text)} 字符）"
                    print(
                        f"⚠️ {label}失败: 模型返回空content, model={shared.CACHE_SUMMARY_MODEL}, "
                        f"finish_reason={finish_reason}{usage_part}"
                    )
                    return ""

        print(f"⚠️ {label}失败: HTTP {response.status_code}, model={shared.CACHE_SUMMARY_MODEL}: {response.text[:500]}")
        return ""
    except Exception as e:
        print(f"⚠️ {label}异常: {e} | type={type(e).__name__} | repr={repr(e)}")
        return ""


# 折叠时保留最近几段旧摘要原文（本轮新生成的段另外全保护，不占这个名额）
SUMMARY_KEEP_RECENT = 2


async def fold_summary_parts(summary_parts: list, protected_tail: int = 0):
    """
    摘要区有界折叠：总字符超过 CACHE_SUMMARY_BUDGET_CHARS 时，把最旧的几段合成一段基础摘要，
    保留最近 SUMMARY_KEEP_RECENT 段旧摘要原文，外加尾部 protected_tail 段本轮新生成的摘要。

    返回新的段列表；无需折叠时原样返回；折叠调用失败返回 None（调用方整份丢弃本轮候选状态）。
    """
    budget = shared.CACHE_SUMMARY_BUDGET_CHARS
    if budget <= 0 or not summary_parts:
        return summary_parts
    total = sum(len(p) for p in summary_parts)
    if total <= budget:
        return summary_parts
    if not shared.CACHE_SUMMARY_MODEL:
        print(f"📝 摘要区{total}字超预算{budget}，但摘要模型未配置，跳过折叠")
        return summary_parts

    keep = SUMMARY_KEEP_RECENT + max(0, protected_tail)
    if len(summary_parts) <= keep:
        print(f"📝 摘要区{total}字超预算{budget}，但只有{len(summary_parts)}段无可折叠（受保护{keep}段不丢）")
        return summary_parts

    old_parts = summary_parts[:-keep]
    recent_parts = summary_parts[-keep:]
    old_total = sum(len(p) for p in old_parts)
    target_chars = max(300, budget // 3)  # 基础摘要目标字数，模型返回后按它校验
    range_header = _combined_summary_range(old_parts)
    body_target_chars = max(100, target_chars - len(range_header) - (1 if range_header else 0))
    old_text = "\n\n".join(f"【第{i + 1}段】\n{p}" for i, p in enumerate(old_parts))
    prompt = f"""下面是同一段对话历史的多段摘要，按时间从早到晚排列。请把它们合并压缩成一段更精简的基础摘要。
仍以我的第一人称视角叙述（自称"我"，称呼对方沿用摘要中的"阿狸"或"狸宝"）。
优先保留：情感节点、关系里程碑、稳定的相处习惯、仍未兑现的约定、双方的决定、仍在进行的话题；重复出现的内容只留一次。
保留双方的关键原话，用引号标注是谁说的。
记录时段和旧摘要里的绝对日期是事实锚点。不得使用会随读取时间变化的相对时间词；能换算时改成绝对日期，缺少锚点时保留事件并标注“具体日期未知”，不得猜测、删除或按本次折叠日期解释。时间规则优先于逐字引用。
只输出摘要正文，不重复输出记录时段。控制在{body_target_chars}字以内。
输出是连续的叙事短句，以"我"为主语，不使用 Markdown 标题、加粗和列表，不写开场白；旧段里的网址、命令、依赖清单不保留。
称呼说错、认错人，以及由此产生的道歉与澄清，属于噪声，整件事不写入摘要。

---
{old_text}
---

合并后的摘要："""

    base = await _call_summary_model(prompt, "摘要折叠")
    if not base:
        return None
    cleaned_base = _strip_model_date_header(base)
    if not cleaned_base:
        print("⚠️ 摘要折叠失败: 模型正文剥离日期段头后为空")
        return None
    if range_header:
        base = f"{range_header}\n{cleaned_base}"
    else:
        base = cleaned_base
    # 不能全信模型守字数：基础摘要必须比被折叠的旧段短，且不超过目标；否则预算形同虚设，按失败走整轮回滚
    if len(base) > target_chars or len(base) >= old_total:
        print(
            f"⚠️ 摘要折叠失败: 模型返回{len(base)}字，超过目标{target_chars}字或不短于原{old_total}字，"
            f"本次折叠结果不保存"
        )
        return None

    folded = [base] + recent_parts
    print(
        f"📝 摘要折叠完成: {len(old_parts)}段/{old_total}字 → 1段/{len(base)}字，"
        f"摘要区 {len(summary_parts)}段/{total}字 → {len(folded)}段/{sum(len(p) for p in folded)}字"
    )
    return folded


def group_by_rounds(history: list) -> list:
    """
    按逻辑轮分组：每个user消息开始一轮，到下一个user前结束。
    一轮可能包含: [user, assistant] 或 [user, assistant(tool_calls), tool, assistant] 等。
    """
    rounds = []
    current_round = []
    for msg in history:
        if msg['role'] == 'user' and current_round:
            rounds.append(current_round)
            current_round = []
        current_round.append(msg)
    if current_round:
        rounds.append(current_round)
    return rounds


def _clean_orphan_tool_messages(history: list, *, log: bool = False) -> list:
    """移除前面没有 assistant(tool_calls) 或 tool 的孤立 tool 消息。"""
    cleaned = []
    orphan_count = 0
    for msg in history:
        if msg.get("role") == "tool":
            prev = cleaned[-1] if cleaned else None
            if prev and (
                prev.get("role") == "tool"
                or (prev.get("role") == "assistant" and prev.get("tool_calls"))
            ):
                cleaned.append(msg)
            else:
                orphan_count += 1
        else:
            cleaned.append(msg)
    if log and orphan_count:
        print(f"⚠️ 清理了 {orphan_count} 条孤立tool消息")
    return cleaned


def _build_memory_extraction_messages(
    context_messages: list,
    assistant_msg: str,
    interval: int,
    assistant_source_id: int = None,
    pending_proactive_messages: list = None,
    assistant_source_event_id: str = None,
) -> tuple[list, int]:
    """按逻辑轮截取近期上下文，并附上挂账主动搭话与本轮最终 assistant 回复。"""
    non_system = [
        msg for msg in (context_messages or [])
        if msg.get("role") != "system" and not msg.get("skip_memory_extract")
    ]
    recent_rounds = group_by_rounds(non_system)[-max(1, interval):]
    messages = []
    included_source_ids = set()
    for round_messages in recent_rounds:
        for msg in round_messages:
            if msg.get("role") not in {"user", "assistant"}:
                continue
            item = {"role": msg.get("role"), "content": msg.get("content", "")}
            source_id = msg.get("_source_message_id")
            if isinstance(source_id, int) and not isinstance(source_id, bool):
                item["_source_message_id"] = source_id
                included_source_ids.add(source_id)
            source_event_id = msg.get("_source_event_id")
            if isinstance(source_event_id, str) and source_event_id:
                item["_source_event_id"] = source_event_id
            messages.append(item)

    # 将窗口前挂账的未提取 proactive_chat 按时间顺序前置拼入，凑成完整问答轮
    pending_items = []
    for p_msg in (pending_proactive_messages or []):
        pid = p_msg.get("id")
        if isinstance(pid, int) and not isinstance(pid, bool) and pid in included_source_ids:
            continue
        text = (p_msg.get("content") or "").strip()
        if not text:
            continue
        item = {"role": p_msg.get("role") or "assistant", "content": text}
        if isinstance(pid, int) and not isinstance(pid, bool):
            item["_source_message_id"] = pid
        p_event_id = p_msg.get("event_id")
        if isinstance(p_event_id, str) and p_event_id:
            item["_source_event_id"] = p_event_id
        pending_items.append(item)
    if pending_items:
        messages = pending_items + messages

    assistant = {"role": "assistant", "content": assistant_msg}
    if isinstance(assistant_source_id, int) and not isinstance(assistant_source_id, bool):
        assistant["_source_message_id"] = assistant_source_id
    if isinstance(assistant_source_event_id, str) and assistant_source_event_id:
        assistant["_source_event_id"] = assistant_source_event_id
    messages.append(assistant)
    return messages, len(recent_rounds)


def _should_rotate(b_rounds_count: int, X: int, a_msgs: list) -> bool:
    """
    判断是否应该触发A区→摘要的轮转。

    rounds模式（默认）：B区轮数 >= X 时触发
    time模式：A区最晚一条消息距今 >= 时间窗口 时触发。
        看的是即将被压缩的整批：只要A区末条仍在窗口内，说明这批里还有新对话，不轮转；
        短时间内大量消息不会被频繁摘要，长时间沉默后恢复聊天时旧A区也能及时退出。
    """
    if b_rounds_count == 0:
        return False

    if shared.CACHE_PARTITION_TRIGGER == "time":
        a_last_time = None
        for msg in reversed(a_msgs):
            t = msg.get('created_at')
            if t:
                a_last_time = t
                break

        if a_last_time:
            now = datetime.now(timezone.utc)
            if a_last_time.tzinfo is None:
                a_last_time = a_last_time.replace(tzinfo=timezone.utc)
            age_minutes = (now - a_last_time).total_seconds() / 60
            return age_minutes >= shared.CACHE_PARTITION_WINDOW

        return b_rounds_count >= X

    return b_rounds_count >= X

# 时间窗口模式下单次请求最大轮转次数（防止一口气压完所有历史）
CACHE_MAX_ROTATIONS = int(os.getenv("CACHE_MAX_ROTATIONS", "2"))


def _apply_breakpoint(msg: dict) -> bool:
    """
    给消息打上 cache_control breakpoint。
    支持 content 为 str 或 list（多模态block数组）两种格式。
    返回 True 表示成功打上，False 表示无法打（比如content为空）。
    """
    content = msg.get('content')

    # content 是纯字符串
    if isinstance(content, str) and content.strip():
        msg['content'] = [{"type": "text", "text": content, "cache_control": shared.make_cache_control()}]
        return True

    # content 是 block 数组（多模态消息）
    if isinstance(content, list):
        # 从后往前找最后一个 text block
        for i in range(len(content) - 1, -1, -1):
            block = content[i]
            if isinstance(block, dict) and block.get("type") == "text" and block.get("text", "").strip():
                block["cache_control"] = shared.make_cache_control()
                return True

    return False


_INTERNAL_MSG_KEYS = {
    "created_at",
    "message_type",
    "proactive_meta",
    "skip_memory_extract",
    "memory_extracted",
    "id",
    "_virtual",
    "_source_message_id",
}
_WEEKDAY_SHORT = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]


def _strip_internal_fields(msg: dict, drop_tool_calls: bool = False) -> dict:
    """剥离仅用于网关内部分区/唤醒判断的元数据，避免污染上游请求体。"""
    drop_keys = _INTERNAL_MSG_KEYS | ({"tool_calls"} if drop_tool_calls else set())
    return {k: v for k, v in msg.items() if k not in drop_keys}


def _proactive_history_prefix(msg: dict) -> str:
    """按消息落库时的 created_at 生成确定性绝对场景头（绝不使用动态相对时间）。"""
    msg_type = msg.get("message_type") or "normal"
    dt_local = _parse_message_local_time(msg.get("created_at"))
    time_label = (
        f"{_WEEKDAY_SHORT[dt_local.weekday()]} {dt_local.strftime('%H:%M')} "
        if dt_local is not None
        else ""
    )
    if msg_type == "proactive_chat":
        return f"[{time_label}隔着手机屏幕给阿狸留的简短微信（仅因她不在身边才简写；当阿狸回复后即恢复平时的完整互动与神态描写）]"
    if msg_type == "proactive_event":
        event_title = ""
        p_meta = msg.get("proactive_meta")
        if isinstance(p_meta, str):
            try:
                p_meta = json.loads(p_meta)
            except (json.JSONDecodeError, TypeError, ValueError):
                p_meta = None
        if isinstance(p_meta, dict):
            event_title = str(p_meta.get("event_title") or "").strip()
        title_part = f"《{event_title}》" if event_title else ""
        return f"[{time_label}你独自一人时的后台手账{title_part}（未发给阿狸，仅作心底刚发生过的小事与探索留痕，除非话头聊到否则绝不主动提起）]"
    if msg_type == "mcp_handoff":
        handoff_title = ""
        p_meta = msg.get("proactive_meta")
        if isinstance(p_meta, str):
            try:
                p_meta = json.loads(p_meta)
            except (json.JSONDecodeError, TypeError, ValueError):
                p_meta = None
        if isinstance(p_meta, dict):
            handoff_title = str(p_meta.get("title") or "").strip()
        title_part = f"《{handoff_title}》" if handoff_title else ""
        return f"[{time_label}从 Gemini 官端打包同步过来的对话摘要{title_part}（用户主动同步给你的跨端背景，自然承接即可）]"
    return ""


def _prefix_message_text(content, prefix: str):
    if not prefix:
        return content
    if isinstance(content, str):
        return f"{prefix}\n{content}" if content else prefix
    if isinstance(content, list):
        blocks = [dict(b) if isinstance(b, dict) else b for b in content]
        for b in blocks:
            if isinstance(b, dict) and b.get("type") == "text":
                old_t = b.get("text", "")
                b["text"] = f"{prefix}\n{old_t}" if old_t else prefix
                return blocks
        blocks.insert(0, {"type": "text", "text": prefix})
        return blocks
    return content


def _merge_content_pair(first_content, second_content):
    """合并相邻同角色消息内容，并保留末段块上的 cache_control。"""
    if isinstance(first_content, str) and isinstance(second_content, str):
        if not first_content:
            return second_content
        if not second_content:
            return first_content
        return f"{first_content}\n\n{second_content}"

    def _to_blocks(c):
        if isinstance(c, list):
            return [dict(b) if isinstance(b, dict) else {"type": "text", "text": str(b)} for b in c]
        if isinstance(c, str) and c:
            return [{"type": "text", "text": c}]
        return []

    b1 = _to_blocks(first_content)
    b2 = _to_blocks(second_content)
    if not b1:
        return second_content
    if not b2:
        return first_content
    # 若第一段尾部带有 cache_control 而合并后第二段在末尾，去掉中间断点以免浪费数量配额
    for b in b1:
        if isinstance(b, dict):
            b.pop("cache_control", None)
    return b1 + b2


def merge_consecutive_assistant_messages(messages: list) -> list:
    """合并连续 assistant 消息，防止 Gemini/Claude 因角色未交替返回 400。"""
    merged = []
    for msg in messages:
        if not isinstance(msg, dict):
            merged.append(msg)
            continue
        prev = merged[-1] if merged else None
        if (
            prev is not None
            and prev.get("role") == "assistant"
            and msg.get("role") == "assistant"
            and not prev.get("tool_calls")
        ):
            combined = dict(prev)
            combined["content"] = _merge_content_pair(prev.get("content"), msg.get("content"))
            if msg.get("tool_calls"):
                combined["tool_calls"] = msg["tool_calls"]
            r1 = prev.get("reasoning_content") or ""
            r2 = msg.get("reasoning_content") or ""
            if r1 or r2:
                combined["reasoning_content"] = f"{r1}\n\n{r2}".strip() if (r1 and r2) else (r1 or r2)
            merged[-1] = combined
        else:
            merged.append(msg)
    return merged


def _prepare_zone_messages(
    msgs: list,
    *,
    drop_tool_calls: bool = False,
    drop_empty_assistant: bool = False,
    drop_proactive_events: bool = False,
) -> list:
    """清洗分区内消息：A区按需剥离 proactive_event/tool_calls，B区纯追加以保护前缀缓存，加绝对场景头、剥离内部字段、合并连续 assistant。"""
    cleaned = []
    for msg in msgs:
        if drop_tool_calls and msg.get("role") == "tool":
            continue
        msg_type = msg.get("message_type") or "normal"
        if drop_proactive_events and msg_type in ("proactive_event", "mcp_handoff"):
            continue
        m = _strip_internal_fields(msg, drop_tool_calls=drop_tool_calls)
        if drop_empty_assistant and m.get("role") == "assistant":
            c = m.get("content")
            is_empty = (not c or not str(c).strip()) if isinstance(c, str) else (not c)
            if is_empty and not m.get("tool_calls"):
                continue
        prefix = _proactive_history_prefix(msg)
        if prefix:
            m["content"] = _prefix_message_text(m.get("content", ""), prefix)
        cleaned.append(m)

    return merge_consecutive_assistant_messages(cleaned)


def _append_tail_user_message(result: list, tail_msg: dict):
    """追加末尾用户消息；若前一条已是 user（如待回复的末句），合并块以保证角色严格交替。"""
    if result and result[-1].get("role") == "user" and tail_msg.get("role") == "user":
        prev = dict(result[-1])
        prev_content = prev.get("content")
        tail_content = tail_msg.get("content", "")
        if isinstance(prev_content, list):
            if isinstance(tail_content, list):
                prev["content"] = prev_content + tail_content
            else:
                prev["content"] = prev_content + [{"type": "text", "text": str(tail_content)}]
        elif isinstance(tail_content, list):
            blocks = [{"type": "text", "text": str(prev_content)}] if prev_content else []
            prev["content"] = blocks + tail_content
        else:
            prev["content"] = _merge_content_pair(prev_content or "", str(tail_content))
        result[-1] = prev
    else:
        result.append(tail_msg)


async def build_partitioned_messages(
    session_id: str,
    all_messages: list,
    base_prompt: str,
    user_message: str,
    conversation_recall_text: str = "",
    memory_text_builder=None,
    *,
    allow_rotation: bool = True,
    temporary_tail_message: dict = None,
    secret_hand_hint: str = "",
    secret_hand_anchor: dict = None,
    secret_anchor_update_out: dict = None,
) -> list:
    """
    分区缓存模式：构建带breakpoint的messages数组。

    结构：
    system: [{人设, BP1}]                        ← 永远命中
    messages:
      [摘要blocks（每段一个block）, 最后BP]       ← 尾部追加，前面命中
      [摘要assistant]
      [A区消息... 最后一条BP2]                    ← 正常轮次不变
      [B区消息... 最后一条BP3]                    ← lookback命中
      [当前user: 时间+记忆+消息 或 唤醒临时纸条]  ← 不缓存
    """
    X = shared.CACHE_PARTITION_X

    non_system = [m for m in all_messages if m.get('role') != 'system']

    current_user_msg = None
    history = non_system[:]
    if temporary_tail_message is None and history and history[-1].get('role') == 'user':
        current_user_msg = history.pop()

    # 防止DB里的重复tool消息导致消息乱序
    history = _clean_orphan_tool_messages(history, log=True)

    # 按逻辑轮分组（解决tool消息导致的轮计数错乱）
    rounds = group_by_rounds(history)
    total_rounds = len(rounds)

    state = await db_conversations.get_session_cache_state(session_id)
    summary_parts = state['summary_parts']
    a_start_round = state['a_start_round']

    if total_rounds < X:
        return await _build_basic_cached(
            history,
            base_prompt,
            user_message,
            current_user_msg,
            summary_parts,
            conversation_recall_text,
            memory_text_builder,
            temporary_tail_message=temporary_tail_message,
            secret_hand_hint=secret_hand_hint,
            secret_hand_anchor=secret_hand_anchor,
            secret_anchor_update_out=secret_anchor_update_out,
        )

    # 计算A/B区（按逻辑轮切片）
    def _slice_zones(cur_a_start: int):
        cur_a_end = cur_a_start + X
        # 保护：如果最新一轮仍在等待工具结果（未闭合），强制把它排除在A区之外，
        # 不管 a_start_round 算出来的边界落在哪里——避免正在进行中的工具调用
        # 被误划进候选摘要区、被剥离 tool_calls/tool 内容，导致模型看不到自己的搜索历史，
        # 反复重新发起搜索（区别于 MIN_B_ROUNDS_FLOOR：那个防的是追赶式轮转掏空B区，
        # 这个防的是B区自然处于低谷期时，正好撞上进行中的工具调用）。
        if history and cur_a_end >= total_rounds:
            last_msg = history[-1]
            round_pending_tool = last_msg.get('role') != 'assistant' or bool(last_msg.get('tool_calls'))
            if round_pending_tool and total_rounds > 0:
                cur_a_end = max(cur_a_start, total_rounds - 1)
        a_groups = rounds[cur_a_start : cur_a_end]
        b_groups = rounds[cur_a_end :]
        a_list = [msg for rnd in a_groups for msg in rnd]
        b_list = [msg for rnd in b_groups for msg in rnd]
        return cur_a_end, a_groups, b_groups, a_list, b_list, len(b_groups)

    a_end_round, a_round_groups, b_round_groups, a_msgs, b_msgs, b_rounds_count = _slice_zones(a_start_round)

    rotation_count = 0
    max_rotations = CACHE_MAX_ROTATIONS if shared.CACHE_PARTITION_TRIGGER == "time" else 999
    # 安全底线：不管追赶式轮转还想推进几次，B区必须至少留1轮。
    # 防止 time 模式下深度历史+连续快速请求导致 a_start_round 追到没有余量，
    # 把正在进行中（尤其是等待工具结果）的当前轮次误划进A区，被剥离tool_calls/tool内容。
    MIN_B_ROUNDS_FLOOR = 1

    # 双重检查按 session 加锁：正常非轮转轮次走零锁快路径；
    # 命中轮转条件时串行化并重读最新 DB 状态，防止连发/双端并发导致重复摘要与状态覆盖。
    if (
        allow_rotation
        and _should_rotate(b_rounds_count, X, a_msgs)
        and (total_rounds - (a_start_round + X)) >= MIN_B_ROUNDS_FLOOR
    ):
        async with _get_session_rotation_lock(session_id):
            state = await db_conversations.get_session_cache_state(session_id)
            summary_parts = list(state['summary_parts'])
            a_start_round = state['a_start_round']
            a_end_round, a_round_groups, b_round_groups, a_msgs, b_msgs, b_rounds_count = _slice_zones(a_start_round)

            # 折叠失败要能整份退回：进循环前把摘要和滑窗留底
            orig_summary_parts = list(summary_parts)
            orig_a_start_round = a_start_round

            while (
                _should_rotate(b_rounds_count, X, a_msgs)
                and rotation_count < max_rotations
                and (total_rounds - (a_start_round + X)) >= MIN_B_ROUNDS_FLOOR
            ):
                rotation_count += 1
                trigger_info = (
                    f"B区{b_rounds_count}轮 >= X={X}"
                    if shared.CACHE_PARTITION_TRIGGER != "time"
                    else f"A区末条消息超出{shared.CACHE_PARTITION_WINDOW}分钟窗口"
                )
                print(f"🔄 轮转#{rotation_count}: session={session_id}, {trigger_info}")

                new_summary = await generate_summary(a_msgs, session_id)
                if new_summary:
                    summary_parts.append(new_summary)
                elif shared.CACHE_SUMMARY_MODEL:
                    # 配置了摘要模型但生成失败（网络/空content等）：中止本次轮转不推进滑窗，
                    # A区消息保留在上下文里，下次请求重试。只有纯轮转模式（模型留空）才无摘要直接滑出。
                    rotation_count -= 1
                    print(f"⚠️ 摘要生成失败，本次轮转中止，下次请求重试（A区消息未丢失）")
                    break

                a_start_round += X
                a_end_round, a_round_groups, b_round_groups, a_msgs, b_msgs, b_rounds_count = _slice_zones(a_start_round)

            if rotation_count > 0:
                # 同一次请求里先轮转再折叠，两次模型调用都在事务外；全部成功才一次落库
                folded = await fold_summary_parts(summary_parts, protected_tail=rotation_count)
                if folded is None:
                    print(f"⚠️ 摘要折叠失败，本次{rotation_count}次轮转整份丢弃，状态不推进，下次请求重试（A区消息未丢失）")
                    summary_parts = orig_summary_parts
                    a_start_round = orig_a_start_round
                    a_end_round, a_round_groups, b_round_groups, a_msgs, b_msgs, b_rounds_count = _slice_zones(a_start_round)
                    rotation_count = 0
                else:
                    summary_parts = folded
                    await db_conversations.save_session_cache_state(session_id, summary_parts, a_start_round)
                    summary_total = sum(len(p) for p in summary_parts)
                    print(f"🔄 轮转完成(共{rotation_count}次): 摘要{len(summary_parts)}段/{summary_total}字, A区{len(a_msgs)}条, B区{len(b_msgs)}条")

    # 拼装messages
    result = []
    if base_prompt:
        result.append({
            "role": "system",
            "content": [{"type": "text", "text": base_prompt, "cache_control": shared.make_cache_control()}]
        })

    # 摘要区（多block，尾部追加模式）
    if summary_parts:
        blocks = [{"type": "text", "text": SUMMARY_CONTEXT_HEADER}]
        for i, part in enumerate(summary_parts):
            item = {"type": "text", "text": part}
            if i == len(summary_parts) - 1:
                item["cache_control"] = shared.make_cache_control()
            blocks.append(item)
        result.append({"role": "user", "content": blocks})
        result.append({"role": "assistant", "content": "好的，我已了解之前的对话内容。"})

    # 定点将 <secret_wish_hint> 挂载到抽牌锚定历史 user 消息末尾（抽牌当轮不重复拼接，滑出窗口后停止注入）
    pending_manual_anchor = bool(
        secret_hand_hint
        and is_pending_manual_secret_anchor(secret_hand_anchor)
        and temporary_tail_message is None
        and current_user_msg is not None
    )
    is_current_draw_turn = temporary_tail_message is None and current_user_msg is None
    if pending_manual_anchor:
        b_msgs_for_zone = b_msgs
        a_msgs_for_zone = a_msgs
    else:
        b_msgs_for_zone, injected_in_b = inject_secret_wish_hint_on_anchor(
            b_msgs,
            secret_hand_hint,
            secret_hand_anchor,
            exclude_last_round=is_current_draw_turn,
            matched_anchor_out=secret_anchor_update_out,
        )
        a_msgs_for_zone = a_msgs
        if not injected_in_b:
            a_msgs_for_zone, _ = inject_secret_wish_hint_on_anchor(
                a_msgs,
                secret_hand_hint,
                secret_hand_anchor,
                exclude_last_round=False,
                matched_anchor_out=secret_anchor_update_out,
            )

    # A区：剥离tool消息、tool_calls与历史proactive_event手账，合并连续assistant后打BP
    cleaned_a = _prepare_zone_messages(
        a_msgs_for_zone,
        drop_tool_calls=True,
        drop_empty_assistant=True,
        drop_proactive_events=True,
    )

    # A区：从末尾往前找第一条非tool消息打BP
    for j in range(len(cleaned_a) - 1, -1, -1):
        if cleaned_a[j].get('role') != 'tool' and _apply_breakpoint(cleaned_a[j]):
            break

    for m in cleaned_a:
        result.append(m)

    # B区：合并连续assistant与剥离内部字段，再从末尾往前打BP
    b_cleaned = _prepare_zone_messages(b_msgs_for_zone, drop_tool_calls=False, drop_empty_assistant=False)

    for j in range(len(b_cleaned) - 1, -1, -1):
        if b_cleaned[j].get('role') != 'tool' and _apply_breakpoint(b_cleaned[j]):
            break

    for m in b_cleaned:
        result.append(m)

    # 跨区边界（如摘要assistant后紧接首条历史assistant）再兜底合并一次
    result = merge_consecutive_assistant_messages(result)

    if temporary_tail_message is not None:
        _append_tail_user_message(result, dict(temporary_tail_message))
    elif current_user_msg:
        parts = [build_time_injection(secret_hand_hint)]

        if (
            shared.MEMORY_ENABLED
            and user_message
            and memory_text_builder
        ):
            mem_text = await memory_text_builder(user_message)
            if mem_text:
                parts.append(mem_text)

        if conversation_recall_text:
            parts.append(conversation_recall_text)

        current_content = current_user_msg['content']
        if pending_manual_anchor:
            from db import secret_cards as db_secret_cards

            cur_hash = db_secret_cards.compute_anchor_text_hash(current_content)
            current_content = _append_hint_to_user_content(current_content, secret_hand_hint)
            if secret_anchor_update_out is not None and cur_hash:
                secret_anchor_update_out["anchor_text_hash"] = cur_hash
                secret_anchor_update_out["anchored_at"] = datetime.now(timezone.utc).isoformat()

        result.append(_assemble_current_user_message(parts, current_content))

    bp_count = 1 + (1 if summary_parts else 0) + (1 if cleaned_a else 0) + (1 if b_msgs else 0)
    summary_total = sum(len(p) for p in summary_parts)
    tool_stripped = len(a_msgs) - len(cleaned_a)
    a_info = f"A区{len(cleaned_a)}条({len(a_round_groups)}轮)" + (f"[剥离{tool_stripped}条tool]" if tool_stripped else "")
    print(f"🔒 分区缓存: BP×{bp_count} | 摘要{'有' if summary_parts else '无'}({len(summary_parts)}段/{summary_total}字) | {a_info} | B区{len(b_msgs)}条({b_rounds_count}轮) | 总{len(result)}条messages")
    return fold_historical_interactive_ui_messages(result)


async def _build_basic_cached(
    history: list,
    base_prompt: str,
    user_message: str,
    current_user_msg: dict,
    summary_parts: list = None,
    conversation_recall_text: str = "",
    memory_text_builder=None,
    *,
    temporary_tail_message: dict = None,
    secret_hand_hint: str = "",
    secret_hand_anchor: dict = None,
    secret_anchor_update_out: dict = None,
) -> list:
    """基础版prompt caching（历史不够分区时的降级模式）"""
    summary_parts = summary_parts or []
    result = []
    if base_prompt:
        result.append({
            "role": "system",
            "content": [{"type": "text", "text": base_prompt, "cache_control": shared.make_cache_control()}]
        })

    # 新建/继承的对话线在历史不足 X 轮时也必须读到继承摘要。
    # 否则 dashboard 和 DB 都显示摘要存在，但首轮请求不会注入。
    if summary_parts:
        blocks = [{"type": "text", "text": SUMMARY_CONTEXT_HEADER}]
        for i, part in enumerate(summary_parts):
            item = {"type": "text", "text": part}
            if i == len(summary_parts) - 1:
                item["cache_control"] = shared.make_cache_control()
            blocks.append(item)
        result.append({"role": "user", "content": blocks})
        result.append({"role": "assistant", "content": "好的，我已了解之前的对话内容。"})

    pending_manual_anchor = bool(
        secret_hand_hint
        and is_pending_manual_secret_anchor(secret_hand_anchor)
        and temporary_tail_message is None
        and current_user_msg is not None
    )
    is_current_draw_turn = temporary_tail_message is None and current_user_msg is None
    if pending_manual_anchor:
        history_for_zone = history
    else:
        history_for_zone, _ = inject_secret_wish_hint_on_anchor(
            history,
            secret_hand_hint,
            secret_hand_anchor,
            exclude_last_round=is_current_draw_turn,
            matched_anchor_out=secret_anchor_update_out,
        )
    h_cleaned = _prepare_zone_messages(history_for_zone, drop_tool_calls=False, drop_empty_assistant=False)

    # 从末尾往前找第一条非tool消息打BP
    for j in range(len(h_cleaned) - 1, -1, -1):
        if h_cleaned[j].get('role') != 'tool' and _apply_breakpoint(h_cleaned[j]):
            break

    for m in h_cleaned:
        result.append(m)

    result = merge_consecutive_assistant_messages(result)

    if temporary_tail_message is not None:
        _append_tail_user_message(result, dict(temporary_tail_message))
    elif current_user_msg:
        parts = [build_time_injection(secret_hand_hint)]

        if (
            shared.MEMORY_ENABLED
            and user_message
            and memory_text_builder
        ):
            mem_text = await memory_text_builder(user_message)
            if mem_text:
                parts.append(mem_text)

        if conversation_recall_text:
            parts.append(conversation_recall_text)

        current_content = current_user_msg['content']
        if pending_manual_anchor:
            from db import secret_cards as db_secret_cards

            cur_hash = db_secret_cards.compute_anchor_text_hash(current_content)
            current_content = _append_hint_to_user_content(current_content, secret_hand_hint)
            if secret_anchor_update_out is not None and cur_hash:
                secret_anchor_update_out["anchor_text_hash"] = cur_hash
                secret_anchor_update_out["anchored_at"] = datetime.now(timezone.utc).isoformat()

        result.append(_assemble_current_user_message(parts, current_content))

    summary_total = sum(len(p) for p in summary_parts)
    bp_count = 1 + (1 if summary_parts else 0) + (1 if history else 0)
    print(f"🔒 基础缓存(降级): BP×{bp_count} | 摘要{'有' if summary_parts else '无'}({len(summary_parts)}段/{summary_total}字) | 历史{len(history)}条 | 总{len(result)}条messages")
    return fold_historical_interactive_ui_messages(result)
