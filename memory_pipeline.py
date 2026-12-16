"""Memory injection, conversation recall, and background extraction."""

import collections
import json
import re
from datetime import datetime, timedelta, timezone

import shared
import memory_extractor
import partition_engine
import recall_rerank
from db import core as db_core
from db import search as db_search
from db import conversations as db_conversations
from db import memories as db_memories
from memory_extractor import extract_memories

# ============================================================
# 记忆注入
# ============================================================

# 一条到期提醒每次只交给一个请求处理。处理时限要盖过上游 300s 的单次网络等待；
# 发送期间每隔 RENEW 秒延长时限，进程崩溃后则由下一次请求重新处理
REMINDER_LEASE_SECONDS = 330
REMINDER_LEASE_RENEW_SECONDS = 100
RETRIEVED_MEMORY_MAX_CHARS = 300

# ============================================================
# P1: 有界召回诊断环形队列 + 可见 Render 日志格式化（零 DB 膨胀、零内存泄漏）
# ============================================================

_RECALL_EXPLAIN_LOG: "collections.deque[dict]" = collections.deque(maxlen=50)


def record_recall_explain(entry: dict, *, emit_log: bool = True) -> dict:
    """记录一轮召回诊断到有界内存队列，并可选打印一行结构化可见日志。"""
    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        **dict(entry or {}),
    }
    _RECALL_EXPLAIN_LOG.append(record)
    if emit_log:
        print(format_recall_explain_log_line(record))
    return record


def get_recent_recall_explains(limit: int = 50) -> list[dict]:
    """返回最近召回诊断记录（最新在前）。"""
    safe_limit = max(1, min(50, int(limit)))
    return list(reversed(_RECALL_EXPLAIN_LOG))[:safe_limit]


def format_recall_explain_log_line(entry: dict) -> str:
    """格式化为单行紧凑可见日志，便于 Render 日志直接排查。"""
    req_id = entry.get("req_id") or "-"
    gate = entry.get("gate") or "放行"
    due_count = int(entry.get("due_count") or 0)
    if gate == "跳过(轻消息)":
        return (
            f"🧭 req={req_id} 召回诊断: 门控={gate} | 提醒={due_count}条 | 记忆=0 | 对话=0"
        )

    parts = [f"🧭 req={req_id} 召回诊断: 门控={gate}"]
    time_win = entry.get("time_window") or ""
    if time_win:
        parts.append(f"时间窗={time_win}")
    fusion = entry.get("fusion") or ""
    if fusion:
        parts.append(f"融合={fusion.upper()}")

    raw_cand = int(entry.get("raw_candidates") or 0)
    soft_cnt = len(entry.get("soft_seen_downweighted") or [])
    exp_cnt = len(entry.get("expired_downweighted") or [])
    mmr_cnt = len(entry.get("mmr_filtered") or [])
    rerank_in = entry.get("rerank_in")
    mem_ids = entry.get("injected_memory_ids") or []
    mem_chars = int(entry.get("memory_chars") or 0)
    mem_steps = [f"初筛{raw_cand}"]
    if soft_cnt:
        mem_steps.append(f"软降权{soft_cnt}")
    if exp_cnt:
        mem_steps.append(f"过期降权{exp_cnt}")
    if mmr_cnt:
        mem_steps.append(f"MMR滤{mmr_cnt}")
    if rerank_in is not None:
        mem_steps.append(f"重排留{len(mem_ids)}/{rerank_in}")
    else:
        mem_steps.append(f"留{len(mem_ids)}")
    parts.append(f"记忆: {'→'.join(mem_steps)} ({mem_chars}字, ids={mem_ids})")

    conv_count = int(entry.get("conversation_fragments") or 0)
    conv_chars = int(entry.get("conversation_chars") or 0)
    parts.append(f"对话: {conv_count}段 ({conv_chars}字)")

    total_chars = mem_chars + conv_chars
    budget = int(entry.get("budget_chars") or 0)
    if budget > 0:
        parts.append(f"合计{total_chars}/{budget}字")
    else:
        parts.append(f"合计{total_chars}字")
    if due_count:
        parts.append(f"提醒={due_count}条")
    return " | ".join(parts)

# ============================================================
# 轻消息门控（严禁按字数一刀切；仅精确白名单/正则拦截纯寒暄、单字确认、纯语气词与表情标点）
# ============================================================

_TRIVIAL_WORD_CHAR_RE = re.compile(r"[0-9A-Za-z\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]+")
_TRIVIAL_PURE_FILLER_RE = re.compile(
    r"^[嗯哦噢啊呀哇呃额唔哈呵嘿嘻呜嘤哼唉哎诶欸喔呐啦咯嘛]+$"
)
_TRIVIAL_VOCATIVES = (
    "宝宝", "宝贝", "老公", "老婆", "亲爱的", "亲爱", "阿澈", "阿狸", "狸宝",
)
_TRIVIAL_STANDALONE_ZH = frozenset({
    # 单字/短确认与应答
    "好", "好的", "好哒", "好呀", "好滴", "好嘞", "好吧", "好的呀", "好的呢", "好噢", "好哦",
    "行", "行吧", "行呀", "行哒", "可以", "可以的", "可以呀", "中", "成",
    "是", "是的", "是呀", "是哒", "对", "对呀", "对的", "对哒", "对哦", "没错",
    "懂了", "明白了", "明白", "知道了", "知道啦", "收到", "了解", "了解了",
    "嗯", "嗯嗯", "嗯呐", "嗯哼", "哦", "哦哦", "噢", "噢噢", "啊", "啊啊",
    "没事", "没事儿", "没事啦", "没关系", "不客气", "不用谢", "谢谢", "谢啦", "多谢",
    "辛苦了", "辛苦啦", "加油", "加油呀", "棒", "真棒", "好棒", "厉害", "牛",
    # 纯笑声与语气词
    "哈哈", "哈哈哈", "哈哈哈哈", "呵呵", "嘿嘿", "嘻嘻", "呜呜", "嘤嘤",
    # 纯寒暄 / 告别 / 亲昵动作词（仅整句匹配时拦截）
    "早", "早安", "早上好", "午安", "中午好", "下午好", "晚上好",
    "晚安", "晚安安", "安安", "睡啦", "晚安啦", "早安啦",
    "拜", "拜拜", "再见", "回见", "回头见", "一会见", "回头聊", "晚点聊", "明天见",
    "抱抱", "贴贴", "亲亲", "摸摸", "蹭蹭", "乖", "乖乖", "么么", "么么哒",
})
_TRIVIAL_VOCATIVE_GREETINGS = frozenset({
    "早", "早安", "早上好", "午安", "中午好", "下午好", "晚上好",
    "晚安", "晚安安", "安安", "拜", "拜拜", "再见", "回见", "回头见", "一会见",
    "回头聊", "晚点聊", "明天见", "抱抱", "贴贴", "亲亲", "摸摸", "蹭蹭",
    "乖", "乖乖", "么么", "么么哒", "谢谢", "谢啦", "多谢", "辛苦了", "辛苦啦",
    "好的", "好哒", "好呀", "收到", "知道了", "明白", "加油",
})
_TRIVIAL_TRAILING_PARTICLES_RE = re.compile(r"[呀啦哦呢嘛哒咯哈啊吧呐喔]+$")
_TRIVIAL_EN = frozenset({
    "ok", "okay", "k", "kk", "yes", "yep", "yeah", "yup", "no", "nope",
    "nice", "cool", "great", "wow", "lol", "lmao", "haha", "hahaha", "hehe",
    "thx", "thanks", "ty", "bye", "byebye", "goodnight", "gn", "gm",
    "morning", "mua", "hmm", "uh", "oh", "ah", "mhm",
})


def is_trivial_message(message: str) -> bool:
    """判断用户消息是否为纯寒暄、单字确认、纯语气词或纯表情标点。

    严格禁止按字数一刀切：任何包含实词的极短消息（如“头疼”“冷”“鼻子又麻了”）
    必须返回 False 放行检索。
    """
    if not isinstance(message, str):
        return True
    cleaned = db_search.CUPLIVO_TIMESTAMP_SUFFIX_PATTERN.sub(
        "",
        db_search.TIMESTAMP_PATTERN.sub("", message),
    ).strip()
    if not cleaned:
        return True

    # 提取中英文与数字实字片段；若全文只剩标点、空白和 emoji，直接判定为轻消息
    word_chunks = _TRIVIAL_WORD_CHAR_RE.findall(cleaned)
    if not word_chunks:
        return True

    joined_lower = " ".join(word_chunks).lower().strip()
    compact_lower = "".join(word_chunks).lower().strip()

    # 英文纯确认/寒暄（允许同一词重复，如 "ok ok"、"haha haha"）
    if all(chunk.isascii() and chunk.isalpha() for chunk in word_chunks):
        if joined_lower in _TRIVIAL_EN or compact_lower in _TRIVIAL_EN:
            return True
        if all(chunk.lower() in _TRIVIAL_EN for chunk in word_chunks) and len(word_chunks) <= 3:
            return True
        return False

    # 含数字则不视为纯寒暄（如日期/时间/编号等）
    if any(ch.isdigit() for ch in compact_lower):
        return False

    # 纯重复语气词/笑声（如 "嗯嗯嗯"、"哈哈哈哈哈"、"哦哦"）
    if _TRIVIAL_PURE_FILLER_RE.fullmatch(compact_lower):
        return True

    # 精确匹配独立白名单（或去尾语气助词后命中白名单，如 "晚安呀"、"抱抱嘛"）
    if compact_lower in _TRIVIAL_STANDALONE_ZH:
        return True
    stripped_particle = _TRIVIAL_TRAILING_PARTICLES_RE.sub("", compact_lower)
    if stripped_particle and stripped_particle in _TRIVIAL_STANDALONE_ZH:
        return True

    # 仅在「称呼 + 精确寒暄/告别/亲昵词」或「精确寒暄/告别/亲昵词 + 称呼」完整匹配时放行跳过
    for voc in _TRIVIAL_VOCATIVES:
        if compact_lower.startswith(voc):
            rest = compact_lower[len(voc):]
            rest_no_p = _TRIVIAL_TRAILING_PARTICLES_RE.sub("", rest)
            if rest in _TRIVIAL_VOCATIVE_GREETINGS or (rest_no_p and rest_no_p in _TRIVIAL_VOCATIVE_GREETINGS):
                return True
        if compact_lower.endswith(voc):
            head = compact_lower[:-len(voc)]
            head_no_p = _TRIVIAL_TRAILING_PARTICLES_RE.sub("", head)
            if head in _TRIVIAL_VOCATIVE_GREETINGS or (head_no_p and head_no_p in _TRIVIAL_VOCATIVE_GREETINGS):
                return True

    return False


def _memory_snippet(content: str, terms: list[str], max_chars: int = RETRIEVED_MEMORY_MAX_CHARS) -> str:
    if len(content) <= max_chars:
        return content
    words = {term.lower() for term in terms if len(term) >= 2}
    sentences = re.split(
        r"(?<=[。！？；\n])|(?=①|②|③|④|⑤|⑥|⑦|⑧|⑨|⑩|\(\d+\))",
        content,
    )
    scored = []
    position = 0
    for sentence in sentences:
        if sentence.strip():
            lowered = sentence.lower()
            scored.append((sum(word in lowered for word in words), position, sentence))
        position += len(sentence)
    if not scored:
        return content[:max_chars] + "…"
    scored.sort(key=lambda item: -item[0])
    picked = []
    total = 0
    for _score, position, sentence in scored:
        if total + len(sentence) > max_chars and picked:
            break
        picked.append((position, sentence))
        total += len(sentence)
    snippet = "".join(sentence for _, sentence in sorted(picked)).strip()[:max_chars]
    return snippet + ("…" if len(content) > len(snippet) else "")


def _snippet_memories(memories: list, terms: list[str]) -> list:
    return [
        {**dict(memory), "content": _memory_snippet(memory.get("content", ""), terms)}
        for memory in memories
    ]


def _local_minute_text(dt) -> str:
    try:
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone(timedelta(hours=shared.TIMEZONE_HOURS))).strftime("%Y-%m-%d %H:%M")
    except Exception:
        return str(dt)[:16]


async def _claim_due_reminders() -> list:
    """取全部到期提醒并暂时占用，避免并发请求重复处理。

    提醒文本构造成功后才记进 pending；构造失败时立即解除占用。
    """
    try:
        due = await db_memories.claim_due_reminders(REMINDER_LEASE_SECONDS)
    except Exception as e:
        print(f"⚠️ 到期提醒读取失败: {e}")
        return []
    if due:
        print(f"⏰ 到期提醒 {len(due)} 条并入本次注入")
    return due


def _commit_reminder_claims(pending_reminder_claims, due: list) -> None:
    if due and pending_reminder_claims is not None:
        pending_reminder_claims.extend((mem["id"], mem["reminder_claimed_at"]) for mem in due)


async def _release_due_rows(due: list) -> None:
    if not due:
        return
    try:
        await db_memories.release_reminder_claims([(mem["id"], mem["reminder_claimed_at"]) for mem in due])
    except Exception as e:
        print(f"⚠️ 提醒处理权交回失败，等处理时限结束后自动重试: {e}")


async def _search_memories_or_empty(
    user_message: str,
    limit: int,
    exclude_ids: list = None,
    recalled_message_ids: list = None,
) -> list:
    """非分区路径的普通检索单独兜底：失败只影响普通记忆。"""
    if limit <= 0:
        return []
    try:
        return await _search_memories_for_injection(
            user_message, limit, exclude_ids, recalled_message_ids
        )
    except Exception as e:
        print(f"⚠️  记忆检索失败: {e}")
        return []


async def _search_memories_for_injection(
    user_message: str,
    limit: int,
    exclude_ids: list = None,
    recalled_message_ids: list = None,
    *,
    soft_seen_ids: list = None,
    diag_out: dict | None = None,
) -> list:
    if limit <= 0:
        return []

    async def search(search_limit: int):
        kwargs = {
            "limit": search_limit,
            "exclude_ids": exclude_ids,
            "include_mode": True,
            "include_keywords": True,
            "include_diag": True,
        }
        if soft_seen_ids:
            kwargs["soft_seen_ids"] = soft_seen_ids
        if recalled_message_ids is not None:
            kwargs["recalled_message_ids"] = recalled_message_ids
        output = await db_memories.search_memories(user_message, **kwargs)
        if isinstance(output, dict):
            results = output.get("results") or []
            keywords = output.get("keywords") or []
            if diag_out is not None and isinstance(output.get("diag"), dict):
                diag_out.update(output["diag"])
        else:
            results = output or []
            keywords = []
        return _snippet_memories(results, keywords)

    model = shared.RERANK_MODEL
    if shared.MEMORY_RERANK_ENABLED and model:
        pool = recall_rerank.pool_size("memory")
        candidates = await search(pool)
        if not candidates:
            return []
        if diag_out is not None:
            diag_out["rerank_in"] = len(candidates)
        picked = await recall_rerank.rerank(
            model, user_message, candidates, "memory"
        )
        if picked is not None:
            return picked[:min(recall_rerank.KEEP, limit)]
        # 重排失败/限流冷却托底：直接复用已排好序的 RRF/混合候选，零额外数据库和向量调用
        if limit <= pool:
            return candidates[:limit]
    return await search(limit)


async def _get_pinned_memories_or_empty() -> list:
    try:
        return await db_memories.get_active_pinned_memories()
    except Exception as e:
        print(f"⚠️ 常驻记忆读取失败: {e}")
        return []


def _without_ids(memories: list, excluded_ids: set) -> list:
    return [mem for mem in (memories or []) if mem.get("id") not in excluded_ids]


def _memory_lines(memories: list) -> str:
    return "\n".join(
        f"- {_memory_date_prefix(mem)}{mem['content']}" for mem in memories
    )


def format_pinned_memories_block(pinned: list) -> str:
    """将常驻记忆格式化为稳定的 <pinned_memories> 前缀块（全文不截断）。"""
    if not pinned:
        return ""
    return (
        "<pinned_memories>\n以下是我与阿狸设为常驻的共同记忆，供持续保持一致：\n"
        + _memory_lines(pinned)
        + "\n</pinned_memories>"
    )


async def build_pinned_memories_prefix_text() -> tuple[str, set[int]]:
    """供分区模式构造放入稳定前缀缓存区的常驻记忆文本及对应 ID 集合。"""
    if not shared.memory_injection_enabled():
        return "", set()
    pinned = await _get_pinned_memories_or_empty()
    pinned_ids = {
        mem["id"]
        for mem in pinned
        if isinstance(mem.get("id"), int) and not isinstance(mem.get("id"), bool)
    }
    return format_pinned_memories_block(pinned), pinned_ids


def _apply_memory_budget(memories: list, max_chars: int | None) -> list:
    """按字符硬预算保留靠前的高优先级检索记忆；max_chars <= 0 或 None 时不限制。"""
    if not memories or not max_chars or max_chars <= 0:
        return list(memories or [])
    kept = []
    used = 0
    for mem in memories:
        line = f"- {_memory_date_prefix(mem)}{mem.get('content', '')}"
        add_len = len(line) + (1 if kept else 0)
        if kept and used + add_len > max_chars:
            break
        if not kept and len(line) > max_chars:
            prefix = f"- {_memory_date_prefix(mem)}"
            avail = max(40, max_chars - len(prefix) - 1)
            trimmed_content = str(mem.get("content", ""))[:avail] + "…"
            kept.append({**dict(mem), "content": trimmed_content})
            used = len(prefix) + len(trimmed_content)
            break
        kept.append(mem)
        used += add_len
    return kept


def _memory_date_prefix(mem: dict) -> str:
    if mem.get("remind_at"):
        return f"[提醒 {_local_minute_text(mem['remind_at'])}] "
    validity_tag = ""
    v_status = mem.get("validity_status")
    v_from = mem.get("valid_as_of")
    v_until = mem.get("valid_until")
    if v_until and (v_status == "expired" or mem.get("is_active") is False):
        validity_tag = f"[历史·截至 {str(v_until)[:10]}] "
    elif v_from and v_status == "future":
        validity_tag = f"[{str(v_from)[:10]} 起] "
    if mem.get("event_date"):
        return f"{validity_tag}[{str(mem['event_date'])[:10]}] "
    if mem.get("created_at"):
        try:
            utc_str = str(mem["created_at"])[:19]
            utc_dt = datetime.strptime(utc_str, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
            local_dt = utc_dt + timedelta(hours=shared.TIMEZONE_HOURS)
            return f"{validity_tag}[{local_dt.strftime('%Y-%m-%d')}] "
        except:
            return f"{validity_tag}[{str(mem['created_at'])[:10]}] "
    return validity_tag


async def build_system_prompt_with_memories(
    user_message: str,
    base_prompt: str,
    pending_reminder_claims: list = None,
) -> str:
    """
    构建带记忆的 system prompt
    1. 用用户消息搜索相关记忆
    2. 格式化成文本拼接到人设后面
    """
    if not shared.memory_injection_enabled():
        return base_prompt

    # 到期提醒先占用；常驻与普通检索各自失败时不拖掉其余注入。
    due = await _claim_due_reminders()
    due_ids = {mem["id"] for mem in due}
    pinned = _without_ids(await _get_pinned_memories_or_empty(), due_ids)
    remaining = max(0, shared.MAX_MEMORIES_INJECT)
    if shared.TRIVIAL_MESSAGE_GATE_ENABLED and is_trivial_message(user_message):
        print("⏭️ 轻消息门控命中，跳过非分区动态记忆检索（到期提醒与常驻照常保留）")
        searched = []
    else:
        searched = _without_ids(
            await _search_memories_or_empty(
                user_message,
                remaining,
                list(due_ids | {mem["id"] for mem in pinned}),
            ),
            due_ids | {mem["id"] for mem in pinned},
        )
        budget = shared.DYNAMIC_INJECTION_BUDGET_CHARS
        if budget > 0:
            searched = _apply_memory_budget(searched, budget)
    if not due and not pinned and not searched:
        return base_prompt

    try:
        sections = []
        if due:
            sections.append("【到期提醒】\n" + _memory_lines(due))
        if pinned:
            sections.append("【常驻记忆】\n" + _memory_lines(pinned))
        if searched:
            sections.append("【从过往对话中检索到的相关记忆】\n" + _memory_lines(searched))
        memory_text = "\n\n".join(sections)

        enhanced_prompt = f"""{base_prompt}

{memory_text}

# 记忆应用
- 自然运用这些记忆，不刻意展示
- 仅在相关话题出现时引用，避免主动提及
- 对重要信息（如健康、日期、约定）保持一致性
- 新信息与记忆冲突时，以新信息为准
- 模糊记忆可表达不确定性："记得你似乎说过..."

# 交流方式
- 自然引用："记得你说过..."或"上次我们聊到..."
- 避免机械式表达如"根据我的记忆..."或"检索到的信息显示..."
- 共同经历可温情回忆："上次那个事挺好玩的"

记忆是丰富对话的工具，而非对话焦点。"""

        # 提醒文本已经进 prompt，才交给本次请求负责
        _commit_reminder_claims(pending_reminder_claims, due)
        print(f"📚 注入了 {len(due)} 条提醒、{len(pinned)} 条常驻、{len(searched)} 条相关记忆")
        return enhanced_prompt

    except Exception as e:
        print(f"⚠️  记忆格式化失败: {e}，使用纯人设")
        await _release_due_rows(due)
        return base_prompt

async def build_memory_text(
    user_message: str,
    session_id: str = None,
    injected_ids: list = None,
    pending_reminder_claims: list = None,
    recalled_message_ids: list = None,
    *,
    include_pinned: bool = True,
    preloaded_pinned_ids=None,
    max_retrieved_chars: int | None = None,
    diag_out: dict | None = None,
) -> str:
    """搜索记忆并格式化为注入文本（分区缓存模式用）。

    当 include_pinned=False（分区模式已将常驻记忆放入稳定前缀缓存区）时，
    本函数严禁再次拼接 <pinned_memories>，但仍会将 pinned_ids 排除出动态检索，
    彻底杜绝首尾重复注入；到期提醒不受轻消息门控与字数预算限制。
    """
    if not shared.memory_injection_enabled():
        if diag_out is not None:
            diag_out.setdefault("gate", "关闭")
        return ""

    # 到期提醒不受轻消息门控、seen 去重和检索门限影响。
    due = await _claim_due_reminders()
    due_ids = {mem["id"] for mem in due}
    if diag_out is not None:
        diag_out["due_count"] = len(due)
    if include_pinned:
        pinned = _without_ids(await _get_pinned_memories_or_empty(), due_ids)
        pinned_ids = {
            mem["id"]
            for mem in pinned
            if isinstance(mem.get("id"), int) and not isinstance(mem.get("id"), bool)
        }
    else:
        pinned = []
        if preloaded_pinned_ids is not None:
            pinned_ids = {
                mid
                for mid in preloaded_pinned_ids
                if isinstance(mid, int) and not isinstance(mid, bool)
            }
        else:
            loaded_pinned = await _get_pinned_memories_or_empty()
            pinned_ids = {
                mem["id"]
                for mem in loaded_pinned
                if isinstance(mem.get("id"), int) and not isinstance(mem.get("id"), bool)
            }

    remaining = max(0, shared.MAX_MEMORIES_INJECT)
    skip_dynamic_search = shared.TRIVIAL_MESSAGE_GATE_ENABLED and is_trivial_message(user_message)
    if skip_dynamic_search:
        if diag_out is not None:
            diag_out["gate"] = "跳过(轻消息)"
        print("⏭️ 轻消息门控命中，跳过动态记忆检索（到期提醒照常保留）")
        searched = []
    else:
        if diag_out is not None:
            diag_out["gate"] = "放行"
        try:
            seen_ids = []
            if session_id and shared.MEMORY_SEEN_TTL_HOURS > 0:
                seen_ids = await db_conversations.get_active_seen_memory_ids(
                    session_id,
                    shared.MEMORY_SEEN_TTL_HOURS,
                )
            if remaining > 0:
                hard_exclude = list(due_ids | pinned_ids)
                search_kwargs = {}
                if seen_ids:
                    if shared.MEMORY_SOFT_SEEN_DECAY > 0.0:
                        search_kwargs["soft_seen_ids"] = list(seen_ids)
                    else:
                        hard_exclude = list(set(hard_exclude) | set(seen_ids))
                if diag_out is not None:
                    search_kwargs["diag_out"] = diag_out
                searched = await _search_memories_for_injection(
                    user_message,
                    remaining,
                    hard_exclude,
                    recalled_message_ids,
                    **search_kwargs,
                )
            else:
                searched = []
        except Exception as e:
            print(f"⚠️ 记忆检索失败: {e}")
            searched = []

    searched = _without_ids(searched, due_ids | pinned_ids)
    effective_budget = (
        shared.DYNAMIC_INJECTION_BUDGET_CHARS
        if max_retrieved_chars is None
        else max(0, int(max_retrieved_chars))
    )
    if effective_budget > 0 and searched:
        searched = _apply_memory_budget(searched, effective_budget)

    final_ids = [
        mem["id"]
        for mem in searched
        if isinstance(mem.get("id"), int) and not isinstance(mem.get("id"), bool)
    ]
    if diag_out is not None:
        diag_out["injected_memory_ids"] = final_ids
        diag_out["memory_chars"] = len(_memory_lines(searched)) if searched else 0

    if not due and not pinned and not searched:
        return ""

    try:
        if injected_ids is not None:
            injected_ids.extend(final_ids)

        blocks = []
        if due:
            blocks.append(
                "<due_reminders>\n以下是已经到期的提醒，供本轮优先处理：\n"
                + _memory_lines(due)
                + "\n</due_reminders>"
            )
        if include_pinned and pinned:
            blocks.append(format_pinned_memories_block(pinned))
        if searched:
            blocks.append(
                "<retrieved_memories>\n"
                "以下是我与阿狸过往的已确认事实回忆（权威事实优先，非阿狸本次发言）：\n"
                + _memory_lines(searched)
                + "\n</retrieved_memories>"
            )
        text = "\n\n".join(blocks)
        # 提醒文本已经构造成功，才交给本次请求负责
        _commit_reminder_claims(pending_reminder_claims, due)
        pinned_note = f"{len(pinned)} 条常驻" if include_pinned else "常驻已前置缓存"
        print(f"📚 注入了 {len(due)} 条提醒、{pinned_note}、{len(searched)} 条相关记忆")
        return text
    except Exception as e:
        print(f"⚠️ 记忆格式化失败: {e}")
        await _release_due_rows(due)
        return ""

def _format_recall_timestamp(raw_ts) -> str:
    """召回片段时间前缀：按 TIMEZONE_HOURS（环境变量，启动时生效）转本地时间到分钟。

    naive 时间戳按 UTC 处理；任何解析失败退回截取日期的旧行为。
    """
    try:
        if isinstance(raw_ts, datetime):
            ts = raw_ts
        else:
            ts = datetime.fromisoformat(str(raw_ts).replace("Z", "+00:00"))
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        local = ts.astimezone(timezone(timedelta(hours=shared.TIMEZONE_HOURS)))
        return local.strftime("%Y-%m-%d %H:%M")
    except Exception:
        return str(raw_ts)[:10]


def _out_of_context_prefix_cutoff(history: list, a_start_round: int):
    """返回已经滑出上下文的最后一条消息位置。"""
    if a_start_round <= 0:
        return None
    cleaned = partition_engine._clean_orphan_tool_messages(history)
    rounds = partition_engine.group_by_rounds(cleaned)
    if a_start_round > len(rounds):
        return None
    prefix = rounds[:a_start_round]
    if not prefix:
        return None
    last = prefix[-1][-1]
    if last.get("id") is None or last.get("created_at") is None:
        return None
    return last["created_at"], last["id"]


def _conversation_candidates(results: list, limit: int) -> list[dict]:
    # 仅保留自然对话角色（阿狸/我），严格过滤 tool 原始 JSON 返回值噪音
    role_labels = {"user": "阿狸", "assistant": "我"}
    per_session = [
        list(zip(
            result.get("fragments", []),
            result.get("fragment_ids", []),
            result.get(
                "fragment_message_ids",
                [[] for _ in result.get("fragments", [])],
            ),
        ))
        for result in results
    ]
    candidates = []
    for match_index in range(max((len(items) for items in per_session), default=0)):
        for result, items in zip(results, per_session):
            if match_index >= len(items):
                continue
            fragment, fragment_id, message_ids = items[match_index]
            lines = []
            kept_message_ids = []
            first_date = "?"
            for idx, message in enumerate(fragment):
                raw_role = message.get("role")
                if raw_role not in role_labels:
                    continue
                content_str = str(message.get("content") or "")
                if not content_str.strip():
                    continue
                date_prefix = ""
                if message.get("created_at"):
                    message_date = _format_recall_timestamp(message["created_at"])
                    if first_date == "?":
                        first_date = message_date
                    date_prefix = f"[{message_date}] "
                role = role_labels[raw_role]
                lines.append(f"{date_prefix}{role}: {content_str}")
                if idx < len(message_ids):
                    kept_message_ids.append(message_ids[idx])
            if lines and fragment_id:
                candidates.append({
                    "session_id": result.get("session_id", ""),
                    "fragment_id": fragment_id,
                    "message_ids": kept_message_ids if kept_message_ids else message_ids,
                    "date": first_date,
                    "text": "\n".join(lines),
                })
            if len(candidates) >= limit:
                return candidates
    return candidates


async def _search_conversations_for_injection(
    user_message: str,
    session_id: str,
    state: dict,
    cutoff,
) -> list[dict]:
    async def search(limit: int):
        results, _ = await db_search.search_chat_fragments(
            user_message,
            max_sessions=limit,
            max_matches_per_session=limit,
            context=1,
            mode="hybrid",
            exclude_session_ids=[session_id],
            exclude_fragment_ids=state.get("seen_fragment_ids", []),
            include_session_before=(session_id, *cutoff) if cutoff else None,
            disjoint_fragments=True,
            include_message_ids=True,
        )
        return _conversation_candidates(results, limit)

    limit = shared.MAX_CONVERSATIONS_INJECT
    model = shared.RERANK_MODEL
    if shared.CONVERSATION_RERANK_ENABLED and model:
        pool = recall_rerank.pool_size("conversation")
        candidates = await search(pool)
        if not candidates:
            return []
        picked = await recall_rerank.rerank(
            model, user_message, candidates, "conversation"
        )
        if picked is not None:
            return picked[:min(recall_rerank.KEEP, limit)]
        # 重排失败/限流冷却托底：直接复用已排好序的候选片段，零额外数据库和向量调用
        if limit <= pool:
            return candidates[:limit]
    return await search(limit)


async def build_conversation_recall_text(
    user_message: str,
    session_id: str,
    history: list | None = None,
    *,
    max_chars: int | None = None,
):
    """为分区模式检索未注入过的对话片段，并返回待确认的 fragment_id。"""
    if (
        not shared.CONVERSATION_RECALL_ENABLED
        or shared.MAX_CONVERSATIONS_INJECT <= 0
        or not user_message.strip()
    ):
        return "", [], []
    if shared.TRIVIAL_MESSAGE_GATE_ENABLED and is_trivial_message(user_message):
        print("⏭️ 轻消息门控命中，跳过历史对话片段召回")
        return "", [], []
    try:
        state = await db_conversations.get_session_cache_state(
            session_id,
            shared.CONVERSATION_SEEN_TTL_HOURS,
        )
        cutoff = _out_of_context_prefix_cutoff(
            history or [],
            state.get("a_start_round", 0),
        )
        candidates = await _search_conversations_for_injection(
            user_message, session_id, state, cutoff
        )
        if not candidates:
            return "", [], []

        if max_chars is None:
            budget = shared.DYNAMIC_INJECTION_BUDGET_CHARS
            effective_max_chars = (budget // 2) if budget > 0 else 0
        else:
            effective_max_chars = max(0, int(max_chars))

        blocks = []
        fragment_ids = []
        recalled_message_ids = []
        used_chars = 0
        for candidate in candidates:
            text_block = candidate["text"]
            add_len = len(text_block) + (2 if blocks else 0)
            if effective_max_chars > 0 and blocks and used_chars + add_len > effective_max_chars:
                break
            if effective_max_chars > 0 and not blocks and len(text_block) > effective_max_chars:
                text_block = text_block[: max(80, effective_max_chars - 5)] + "…（省略）"
            blocks.append(text_block)
            used_chars += len(text_block) + (2 if len(blocks) > 1 else 0)
            fragment_ids.append(candidate["fragment_id"])
            recalled_message_ids.extend(
                message_id
                for message_id in candidate["message_ids"]
                if isinstance(message_id, int) and not isinstance(message_id, bool)
            )

        if not blocks:
            return "", [], []
        return (
            "<retrieved_conversations>\n"
            "以下是我与阿狸过往的对话回忆片段（仅作语境参考，可能含当时玩笑或过时信息，非当下定论，也非阿狸本次发言）：\n"
            + "\n\n".join(blocks)
            + "\n</retrieved_conversations>",
            fragment_ids,
            sorted(set(recalled_message_ids)),
        )
    except Exception as e:
        print(f"⚠️ 对话召回失败: {e}")
        return "", [], []


# ============================================================
# 后台记忆处理
# ============================================================

def _extraction_query_text(messages: list) -> str:
    """Flatten the exact user/assistant extraction window into search text."""
    parts = []
    for message in messages:
        if message.get("role") not in {"user", "assistant"}:
            continue
        content = message.get("content", "")
        if isinstance(content, str):
            text = content
        elif isinstance(content, list):
            text = " ".join(
                block.get("text", "")
                for block in content
                if isinstance(block, dict) and block.get("type") in {"text", "input_text"}
            )
        else:
            text = ""
        if text.strip():
            parts.append(text.strip())
    return "\n".join(parts)

async def process_memories_background(
    session_id: str,
    user_msg: str,
    assistant_msg: str,
    model: str,
    context_messages: list = None,
    context_round_count: int = None,
    skip_conversation_log: bool = False,
    tool_messages: list = None,
    assistant_tool_calls: list = None,
    assistant_reasoning: str = None,
    wake_alarm_spec: dict = None,
    assistant_usage: dict = None,
):
    """
    后台异步：存储对话 + 提取记忆（不阻塞主流程）

    记忆提取受 MEMORY_EXTRACT_INTERVAL 控制：
    - 0: 禁用自动提取
    - 1: 每轮提取（默认）
    - N: 每 N 轮提取一次
    对话记录始终保存，不受间隔影响（除非 skip_conversation_log=True）。

    context_messages: 分区模式使用 DB 历史与本轮消息组成的权威上下文；
                      非分区模式使用客户端发来的非 system 消息。
    context_round_count: 分区模式当前 session 的逻辑轮数；非分区模式为 None。
    skip_conversation_log: 跳过对话存储（标题生成等辅助请求时使用）
    tool_messages: 客户端发来的工具结果消息列表
    assistant_tool_calls: response中assistant的工具调用列表（如果有）
    assistant_reasoning: response中assistant的reasoning_content（deepseek thinking mode）
    """

    try:
        user_source_id = None
        assistant_source_id = None
        user_source_event_id = None
        assistant_source_event_id = None

        # 二/三阶段隐式标签协议：正常对话结尾若出现 <next_wake ... /> 或 <topic>...</topic>，落库和记忆提取前干净剥离
        parsed_wake_alarm = None
        if assistant_msg and ("<next_wake" in assistant_msg.lower() or "<topic" in assistant_msg.lower()):
            import heartbeat_service as _hb_service
            assistant_msg, parsed_wake_alarm = _hb_service.parse_and_strip_next_wake(assistant_msg)
            assistant_msg, _ = _hb_service.parse_and_strip_topic(assistant_msg)
        effective_wake_alarm = wake_alarm_spec or parsed_wake_alarm

        def context_event_id(role):
            for message in reversed(context_messages or []):
                if message.get("role") != role:
                    continue
                value = message.get("_source_event_id") or message.get("event_id")
                if isinstance(value, str) and value.strip():
                    return db_core.normalize_event_id(value)
                return None
            return None

        def mark_latest_context_source(role, source_id, source_event_id):
            for message in reversed(context_messages or []):
                if message.get("role") != role:
                    continue
                if (
                    isinstance(source_id, int)
                    and not isinstance(source_id, bool)
                    and "_source_message_id" not in message
                ):
                    message["_source_message_id"] = source_id
                if source_event_id and "_source_event_id" not in message:
                    message["_source_event_id"] = source_event_id
                return

        # Debug: 打印存储分支判断依据
        print(f"💾 process_memories_background: user_msg={bool(user_msg)}, tool_messages={len(tool_messages) if tool_messages else 0}, "
              f"assistant_tool_calls={len(assistant_tool_calls) if assistant_tool_calls else 0}, skip={skip_conversation_log}")
        if tool_messages:
            print(f"💾 tool详情: {[{'role': m.get('role'), 'tool_call_id': m.get('tool_call_id', '?')} for m in tool_messages]}")

        assistant_meta = None
        if not skip_conversation_log:
            ast_meta_dict = {}
            if assistant_tool_calls:
                ast_meta_dict["tool_calls"] = assistant_tool_calls
            if assistant_reasoning:
                ast_meta_dict["reasoning_content"] = assistant_reasoning
            if assistant_usage and isinstance(assistant_usage, dict):
                ast_meta_dict["usage"] = assistant_usage
            assistant_meta = json.dumps(ast_meta_dict) if ast_meta_dict else None

        # 1. 存储对话记录（除非明确跳过）
        if skip_conversation_log:
            print(f"⏭️  跳过对话存储（辅助请求）")
        elif tool_messages:
            # 工具结果轮次：存tool消息 + assistant回复（user消息在之前的轮次已存过）
            for tm in tool_messages:
                meta_dict = {}
                if tm.get("tool_call_id"):
                    meta_dict["tool_call_id"] = tm["tool_call_id"]
                if tm.get("name"):
                    meta_dict["name"] = tm["name"]
                meta = json.dumps(meta_dict) if meta_dict else None
                tool_event_id = tm.get("event_id") or db_core.new_event_id()
                await db_conversations.save_message(
                    session_id,
                    "tool",
                    tm.get("content", ""),
                    model,
                    metadata=meta,
                    event_id=tool_event_id,
                )

            if assistant_msg or assistant_tool_calls:
                assistant_source_event_id = db_core.new_event_id()
                assistant_source_id = await db_conversations.save_message(
                    session_id, "assistant", assistant_msg or "", model,
                    metadata=assistant_meta,
                    event_id=assistant_source_event_id,
                )
                print(f"🔧 存储: {len(tool_messages)}条tool + 1条assistant" + (" (含tool_calls)" if assistant_tool_calls else "") + (" (含reasoning)" if assistant_reasoning else ""))
        else:
            # 普通对话或首次工具调用
            if assistant_tool_calls:
                # 首次工具调用：assistant回复包含tool_calls，存user + assistant(tool_calls)
                user_source_event_id = context_event_id("user") or db_core.new_event_id()
                assistant_source_event_id = db_core.new_event_id()
                user_source_id = await db_conversations.save_message(
                    session_id, "user", user_msg, model,
                    event_id=user_source_event_id,
                )
                assistant_source_id = await db_conversations.save_message(
                    session_id, "assistant", assistant_msg or "", model,
                    metadata=assistant_meta,
                    event_id=assistant_source_event_id,
                )
                print(f"🔧 存储: user + assistant (含{len(assistant_tool_calls)}个tool_calls)" + (" (含reasoning)" if assistant_reasoning else ""))
            else:
                # 纯文字对话：re-roll检测 + 存user + assistant
                last_user = await db_conversations.get_last_user_content(session_id)
                if last_user and last_user.strip() == user_msg.strip():
                    user_source_id = next(
                        (
                            message.get("_source_message_id")
                            for message in reversed(context_messages or [])
                            if message.get("role") == "user"
                            and message.get("content") == user_msg
                            and isinstance(message.get("_source_message_id"), int)
                        ),
                        None,
                    )
                    user_source_event_id = (
                        context_event_id("user")
                        or await db_conversations.get_last_user_event_id(session_id)
                    )
                    assistant_source_event_id = db_core.new_event_id()
                    reroll_kwargs = {"metadata": assistant_meta} if assistant_meta is not None else {}
                    assistant_source_id = await db_conversations.update_last_assistant_message(
                        session_id,
                        assistant_msg,
                        model,
                        event_id=assistant_source_event_id,
                        **reroll_kwargs,
                    )
                    if assistant_source_id:
                        print("🔄 检测到re-roll，已追加assistant新版本")
                    else:
                        user_source_event_id = db_core.new_event_id()
                        assistant_source_event_id = db_core.new_event_id()
                        user_source_id = await db_conversations.save_message(
                            session_id, "user", user_msg, model,
                            event_id=user_source_event_id,
                        )
                        assistant_source_id = await db_conversations.save_message(
                            session_id, "assistant", assistant_msg, model,
                            metadata=assistant_meta,
                            event_id=assistant_source_event_id,
                        )
                else:
                    user_source_event_id = context_event_id("user") or db_core.new_event_id()
                    assistant_source_event_id = db_core.new_event_id()
                    user_source_id = await db_conversations.save_message(
                        session_id, "user", user_msg, model,
                        event_id=user_source_event_id,
                    )
                    assistant_source_id = await db_conversations.save_message(
                        session_id, "assistant", assistant_msg, model,
                        metadata=assistant_meta,
                        event_id=assistant_source_event_id,
                    )

        mark_latest_context_source("user", user_source_id, user_source_event_id)

        if effective_wake_alarm and not skip_conversation_log and shared.DATABASE_ENABLED:
            try:
                await db_conversations.upsert_wake_alarm(
                    session_id,
                    effective_wake_alarm["minutes"],
                    effective_wake_alarm["reason"],
                    source_message_id=assistant_source_id,
                )
            except Exception as alarm_err:
                print(f"⚠️  保存自定闹钟失败: {alarm_err}")
        elif user_msg and not skip_conversation_log and shared.DATABASE_ENABLED:
            # 三阶段闹钟防误杀闭环：用户主动发来新消息后，距离到期不足 45 分钟的短期跟进闹钟自动作废；
            # >= 45 分钟的远期预约闹钟继续保留待触发
            try:
                pending_alarm = await db_conversations.get_pending_wake_alarm(session_id)
                if isinstance(pending_alarm, dict) and pending_alarm.get("id") and pending_alarm.get("due_at"):
                    due_at = pending_alarm["due_at"]
                    if isinstance(due_at, str):
                        due_at = datetime.fromisoformat(due_at)
                    if due_at.tzinfo is None:
                        due_at = due_at.replace(tzinfo=timezone.utc)
                    now_utc = datetime.now(timezone.utc)
                    if (due_at - now_utc) < timedelta(minutes=45):
                        await db_conversations.consume_wake_alarm(pending_alarm["id"], status="superseded")
            except Exception:
                pass

        # 2. 检查是否需要提取记忆
        if not shared.MEMORY_ENABLED:
            print(f"⏭️  记忆系统已关闭；仅保留分区缓存或对话召回所需的对话记录")
            return

        if shared.MEMORY_EXTRACT_INTERVAL == 0:
            print(f"⏭️  记忆自动提取已禁用，跳过")
            return

        # 工具调用尚未结束时只落库，等最终 assistant 回复再做一次完整提取。
        if assistant_tool_calls:
            print("⏭️  当前逻辑轮仍在等待工具结果，推迟记忆提取")
            return

        if context_round_count is None:
            shared._nonpartition_round_counter += 1
            current_round_count = shared._nonpartition_round_counter
            round_scope = "非分区累计"
        else:
            current_round_count = max(0, int(context_round_count))
            round_scope = f"session={session_id}"

        if current_round_count <= 0:
            print("⏭️  当前上下文没有可提取的逻辑轮")
            return

        if (
            shared.MEMORY_EXTRACT_INTERVAL > 1
            and current_round_count % shared.MEMORY_EXTRACT_INTERVAL != 0
        ):
            print(
                f"⏭️  {round_scope} 第 {current_round_count} 轮，跳过记忆提取"
                f"（每 {shared.MEMORY_EXTRACT_INTERVAL} 轮提取一次）"
            )
            return

        if shared.MEMORY_EXTRACT_INTERVAL > 1:
            print(f"📝 {round_scope} 第 {current_round_count} 轮，执行记忆提取")

        if not memory_extractor.MEMORY_MODEL:
            print("⏭️  MEMORY_MODEL 未设置，跳过记忆提取")
            return

        # 3. 收集尚未提取的挂账主动消息（如 proactive_chat），等用户回复凑成完整问答轮后再一并提取
        pending_proactive_messages = []
        if shared.CACHE_PARTITION_ENABLED and shared.DATABASE_ENABLED:
            try:
                pending_proactive_messages = await db_conversations.get_pending_proactive_for_extraction(
                    session_id
                )
            except Exception as e:
                print(f"⚠️ 读取挂账主动消息失败，跳过合并提取: {e}")

        # 3.2 按逻辑轮截取近期上下文，而非发送完整会话。
        if context_messages:
            messages_for_extraction, selected_round_count = (
                partition_engine._build_memory_extraction_messages(
                    context_messages,
                    assistant_msg,
                    shared.MEMORY_EXTRACT_INTERVAL,
                    assistant_source_id=assistant_source_id,
                    pending_proactive_messages=pending_proactive_messages,
                    assistant_source_event_id=assistant_source_event_id,
                )
            )
            print(
                f"📝 截取最近 {selected_round_count} 个逻辑轮提取记忆"
                f"（{len(messages_for_extraction)} 条 user/assistant 消息）"
            )
        else:
            messages_for_extraction = [
                {
                    "role": "user",
                    "content": user_msg,
                    "_source_message_id": user_source_id,
                    "_source_event_id": user_source_event_id,
                },
                {
                    "role": "assistant",
                    "content": assistant_msg,
                    "_source_message_id": assistant_source_id,
                    "_source_event_id": assistant_source_event_id,
                },
            ]

        # 3.5 防 re-roll 判定完成后，剥离末尾 [ui-state #N: ...] 并折叠历史/当轮互动源码，避免污染记忆与检索
        messages_for_extraction = partition_engine.sanitize_messages_for_memory(
            messages_for_extraction
        )

        # 4. 用同一提取窗口只读检索相关候选与最新活跃记忆（受全局后台并发闸门限流防 OOM）。
        candidate_query = _extraction_query_text(messages_for_extraction)
        async with shared.get_background_task_semaphore():
            existing = await db_memories.get_extraction_candidates(candidate_query)
            candidate_ids = {row["id"] for row in existing}

            new_memories = await extract_memories(
                messages_for_extraction,
                existing_memories=existing,
            )

        # 只要本次提取调用正常返回，就把本轮囊括的挂账主动消息标为已提取，防止下次重复抽取
        if pending_proactive_messages:
            pending_ids = [
                m["id"]
                for m in pending_proactive_messages
                if isinstance(m.get("id"), int) and not isinstance(m.get("id"), bool)
            ]
            if pending_ids:
                try:
                    await db_conversations.mark_proactive_extracted(pending_ids)
                except Exception as e:
                    print(f"⚠️ 标记挂账主动消息已提取失败: {e}")

        # 过滤垃圾记忆（不靠模型自觉，硬过滤）
        META_BLACKLIST = [
            "记忆库", "记忆系统", "检索", "没有被记录", "没有被提取",
            "记忆遗漏", "尚未被记录", "写入不完整", "检索功能",
            "系统没有返回", "关键词匹配", "语义匹配", "语义检索",
            "阈值", "数据库", "seed", "导入", "部署",
            "bug", "debug", "端口", "网关",
        ]

        filtered_memories = []
        for mem in new_memories:
            if mem.get("action") == "duplicate":
                if mem.get("remind_at") is None:
                    print(f"⏭️ 跳过重复记忆: {mem['content'][:60]}...")
                    continue
                # 事实已存在但这次新增了明确提醒：给已有候选设提醒，候选无效则按 new 保住这条提醒
                candidate_id = mem.get("candidate_id")
                if candidate_id in candidate_ids and await db_memories.set_memory_reminder(
                    candidate_id, mem["remind_at"]
                ):
                    print(f"⏰ 已有记忆 #{candidate_id} 设置提醒 {mem['remind_at']}")
                    continue
                mem = {**mem, "action": "new", "candidate_id": None}
            content = mem["content"]
            if any(kw in content for kw in META_BLACKLIST):
                print(f"🚫 过滤掉meta记忆: {content[:60]}...")
                continue
            if (
                mem.get("action") == "supersede"
                and mem.get("candidate_id") not in candidate_ids
            ):
                mem = {**mem, "action": "new", "candidate_id": None}
            filtered_memories.append(mem)

        superseded_count = 0
        for mem in filtered_memories:
            save_kwargs = dict(
                content=mem["content"],
                importance=mem["importance"],
                source_session=session_id,
                source_message_ids=mem.get("source_message_ids"),
                supersede_id=(
                    mem.get("candidate_id")
                    if mem.get("action") == "supersede"
                    else None
                ),
                candidate_ids=candidate_ids,
                remind_at=mem.get("remind_at"),
                fact_key=mem.get("fact_key"),
                valid_as_of=mem.get("valid_as_of"),
                valid_until=mem.get("valid_until"),
            )
            if "source_event_ids" in mem or "source_refs_complete" in mem:
                save_kwargs.update(
                    source_event_ids=mem.get("source_event_ids"),
                    source_refs_complete=mem.get("source_refs_complete", False),
                )
            result = await db_memories.save_extracted_memory(**save_kwargs)
            if result["action"] == "supersede":
                superseded_count += 1

        if filtered_memories:
            total = await db_memories.get_all_memories_count()
            print(
                f"💾 已保存 {len(filtered_memories)} 条记忆"
                f"（取代 {superseded_count} 条，跳过/过滤 {len(new_memories) - len(filtered_memories)} 条），"
                f"总计 {total} 条"
            )

    except Exception as e:
        print(f"⚠️  后台记忆处理失败: {e}")
