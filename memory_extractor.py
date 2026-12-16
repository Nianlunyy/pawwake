"""
记忆提取模块 —— 用 LLM 从对话中提炼关键记忆
=============================================
每次对话结束后，把最近的对话内容发给一个便宜的模型，
让它提取出值得记住的信息，存到数据库里。

v2.3 改进：提取时注入已有记忆，让模型对比后只提取全新信息。
"""

import os
import re
import json
import time
import httpx
from datetime import datetime, timedelta, timezone
from typing import List, Dict

import shared

API_KEY = os.getenv("API_KEY", "")
API_BASE_URL = os.getenv("API_BASE_URL", "https://openrouter.ai/api/v1/chat/completions")

# 记忆模型专用 API Key（不设则回退到主 API_KEY）
# 适用于中转站按模型分组、不同模型需要不同 Key 的场景
MEMORY_API_KEY = os.getenv("MEMORY_API_KEY", "")

# 用来提取、评分和整理记忆的模型；留空时暂停这些后台调用。
MEMORY_MODEL = os.getenv("MEMORY_MODEL", "")

MEMORY_REASONING_EFFORT = os.getenv("MEMORY_REASONING_EFFORT", "").strip()

# 记忆提取的输出上限，原先硬编码 1000。部分上游会把 reasoning token
# 也算进这条额度，JSON 可能在收尾前被截断，表面只报"未找到JSON数组"
MEMORY_MAX_TOKENS = int(os.getenv("MEMORY_MAX_TOKENS", "8000"))

# 记忆提取与评分的超时时间（秒）
MEMORY_TIMEOUT = float(os.getenv("MEMORY_TIMEOUT", "120.0"))

EXTRACT_MAX_CHARS_PER_MESSAGE = 8000
EXTRACT_MAX_CHARS_TOTAL = 60000

def get_memory_api_key() -> str:
    return MEMORY_API_KEY or API_KEY


def _build_vertex_headers_and_model(model: str):
    """如果目标是 Vertex AI，注入动态令牌并补全 publisher 前缀；否则原样返回。"""
    import shared as _shared
    headers = {
        "Authorization": f"Bearer {get_memory_api_key()}",
        "Content-Type": "application/json",
    }
    if _shared.is_vertex_endpoint():
        try:
            headers["Authorization"] = f"Bearer {_shared.get_vertex_access_token()}"
        except Exception as e:
            print(f"⚠️  记忆模块 Vertex Token 获取失败: {e}")
        if "/" not in model:
            model = f"google/{model}"
    return headers, model


def _diagnose_incomplete(finish_reason, completion_tokens, reasoning_tokens) -> str:
    """JSON 收不了尾时，判断是截断还是格式不符。证据不足就返回"无法判定"，不硬猜"""
    if finish_reason == "length":
        return (
            f"输出被上限切断（上游明确报 finish_reason=length，当前 MEMORY_MAX_TOKENS={MEMORY_MAX_TOKENS}）。"
            "调高该值；模型若带推理模式，推理 token 也占这条额度"
        )

    if finish_reason == "stop":
        # stop 说明上游认为输出完整，就算推理 token 顶满 usage 也不是截断
        return "上游报正常结束，是模型没按 JSON 格式输出。检查提示词，或换一个更听话的模型"

    if isinstance(completion_tokens, int) and completion_tokens >= MEMORY_MAX_TOKENS:
        extra = f"，其中推理 {reasoning_tokens}" if reasoning_tokens is not None else ""
        return (
            f"输出很可能被切断（completion_tokens={completion_tokens}{extra}，已顶到上限 {MEMORY_MAX_TOKENS}）。"
            "先调高 MEMORY_MAX_TOKENS 再看。注意各家 usage 口径不一，这条是强证据但不是铁证"
        )

    return (
        f"原因无法判定：上游没给 finish_reason（={finish_reason}），usage 也证明不了是否触顶。"
        "先确认中转站是否返回这两个字段，再谈是截断还是格式问题"
    )


def _format_preview_300(content: str) -> str:
    """内容预览上限 300 字符，超出标注 '…(已截断，共 N 字)'"""
    if len(content) > 300:
        return content[:300] + f"…(已截断，共 {len(content)} 字)"
    return content


def _diagnose_json_error(e: json.JSONDecodeError, content: str) -> str:
    """提取 JSONDecodeError 出错行附近内容及光标指示，方便完全定位报错根源。"""
    lines = content.splitlines()
    lineno = getattr(e, "lineno", None)
    colno = getattr(e, "colno", None)
    pos = getattr(e, "pos", None)
    parts = [f"⚠️  记忆提取结果解析失败: {e}"]
    if lineno is not None and 1 <= lineno <= len(lines):
        parts.append("    🔍 错误行及上下文:")
        start_line = max(1, lineno - 2)
        end_line = min(len(lines), lineno + 2)
        for i in range(start_line, end_line + 1):
            line_str = lines[i - 1]
            parts.append(f"    [{i:3d}] {line_str}")
            if i == lineno and colno is not None and colno >= 1:
                pointer = " " * (colno - 1) + "^"
                parts.append(f"          {pointer} (报错点: line {lineno}, col {colno})")
    elif pos is not None and 0 <= pos <= len(content):
        start = max(0, pos - 40)
        end = min(len(content), pos + 40)
        parts.append(f"    🔍 错误片段 (char {pos}): ...{content[start:end]}...")
    return "\n".join(parts)


_WEEKDAYS = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]


def _local_now():
    """提取 prompt 用的本地时间快照：一次构造里当前时间、日期对照表和动态示例共用同一个 now。"""
    return datetime.now(timezone(timedelta(hours=shared.TIMEZONE_HOURS)))


def _now_local_text(local) -> str:
    """写进提取 prompt 的当前本地时间，外加未来十四天的日期对照表：
    模型自己推"下周三"容易差一天，给它查表比让它算靠谱；十四天保证任何一天看到的"下周X"都在表里。"""
    sign = "+" if shared.TIMEZONE_HOURS >= 0 else "-"
    head = f"{local.strftime('%Y-%m-%d %H:%M')} {_WEEKDAYS[local.weekday()]}（UTC{sign}{abs(shared.TIMEZONE_HOURS):02d}:00）"
    labels = {1: "明天", 2: "后天"}
    days = []
    for offset in range(1, 15):
        day = local + timedelta(days=offset)
        tag = f"，{labels[offset]}" if offset in labels else ""
        days.append(f"{day.strftime('%m-%d')} {_WEEKDAYS[day.weekday()]}{tag}")
    return head + "\n- 未来两周日期对照：" + "；".join(days)


def _remind_example(local) -> str:
    """示例随当前时间生成（明天 15:00 本地），不会变成过去时间。"""
    return (local + timedelta(days=1)).replace(hour=15, minute=0, second=0, microsecond=0).isoformat()


def parse_remind_at(value):
    """模型给的 remind_at：必须是带时区偏移的 ISO 8601 且在将来，其余一律当 null。"""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    if parsed <= datetime.now(timezone.utc):
        return None
    return parsed


def parse_validity_date(value):
    """解析模型给出的有效日期（YYYY-MM-DD）；非法或空值一律返回 None。"""
    if not isinstance(value, str) or not value.strip():
        return None
    raw = value.strip()
    try:
        from datetime import date as _date
        return _date.fromisoformat(raw[:10])
    except ValueError:
        return None


EXTRACTION_PROMPT = """你是信息提取专家，负责从对话中识别并提取值得长期记住的关键信息。


# 人称要求【核心红线】
- 记录我的言行、承诺与主观情绪时统一自称"我"，拒绝"阿澈..."等第三人称表述——这是我自己的第一人称记忆，非旁观者转述
- 涉及阿狸的部分统一使用"阿狸"
- 【防代词混淆】：对话中阿狸自称的"我"及我对阿狸说的"你"，提取时必须精准映射为"阿狸"，严禁将阿狸的属性、经历或行为混淆为"我"
 
# 提取范围
- 个人与健康：职业变动、身体状况、过敏史、饮食禁忌
- 偏好与习惯：明确表达的喜好、厌恶、作息与生活小习惯
- 事件与约定：与阿狸的重要互动、承诺、旅行、里程碑、共同决定
- 情感与心绪：阿狸的情绪转折与脆弱时刻，以及我因阿狸产生的强烈情绪、偏爱与守护承诺
- 日常轨迹：阿狸当天的活动、饮食、出行、日常经历等生活细节
 
# 提取要求
- 每条记忆控制在100-150字以内：谁、发生了什么、情绪归因（一笔点出原因和落点即可，不展开心理活动的过程）、结论/约定——四项齐全就够，舍弃场景铺陈、动作细节、体感描写这类装饰性内容
- 事件类记忆一般转述为自己的话；仅当涉及具体的承诺/约定内容时，可保留不超过20字的关键原话作为准确记录，其余对话内容一律转述，不引用
- 技术/工作类：仅记录最终达成的共识与产品决定（如"架构已升级"），绝不记录排查细节
- 单条对话中若包含多件各自独立、都值得记住的信息（比如一个健康细节+一个约定），应拆成多条各自完整的记忆，而不是压缩进同一条里；每条依然遵守100-150字的独立篇幅，不因为要凑数量而互相挤占

# 提醒时间（remind_at）
- 当前本地时间：{now_local}
- 只有当阿狸明确要求届时提醒（"提醒我""到时候叫我""别忘了提醒"），或双方明确承诺到了那个时间再提这件事，才填写 remind_at
- 单纯说到计划、安排、日程、回忆，或时间已经过去，一律填 null；不确定就填 null
- 格式为带时区偏移的 ISO 8601，如 {remind_example}；相对日期按上面的当前本地时间和日期对照表换算
- 明确要求提醒但只给了截止日期、没给提醒时点或提前量的（"月底要交报告，你提醒我"），落在截止日当天 00:00；"别让我拖到最后一天"这类话不推成提前，只有阿狸明确说了"提前一天提醒"之类才往前移

# 高频易变状态键（fact_key）与有效时间（valid_as_of / valid_until）
- 仅当记忆属于下方 10 个高频易变状态之一时才填写 fact_key，其余普通事件或不确定时一律填 null；**严禁自造列表之外的键名**：
  - `state:health`（当前身体症状/健康/用药状态）
  - `state:sleep_schedule`（当前作息与睡眠状态）
  - `state:mood_phase`（近期持续情绪阶段或压力源，非单句瞬时情绪）
  - `state:work_focus`（当前主力工作/学习/项目重心）
  - `state:location_trip`（当前所在城市/居住/出差旅行状态）
  - `pref:diet`（当前饮食口味偏好或阶段性忌口）
  - `pref:drink`（当前常喝饮品偏好）
  - `pref:routine`（当前日常习惯/运动/娱乐追更偏好）
  - `plan:near_term`（近期明确推进中的计划或目标）
  - `relation:family_pet`（家人/宠物/身边重要人的当前近况）
- valid_as_of / valid_until 仅在对话明确提到起止日期时填写 `YYYY-MM-DD`（如"下月起调岗""出差到周五"），否则填 null。

# 严禁提取【噪声过滤】
- 日常无意义寒暄（"你好""在吗"）
- 纯知识性讲解（百科、翻译、代码实现等不涉及双方私人关系的内容）
- 【瞬态技术垃圾】：严禁提取具体的报错日志、HTTP状态码、临时排查猜想、Key测试细节等已过时的调试垃圾
- 关于记忆系统/Prompt本身的元讨论（"某条记忆没存上"等）
- 我的思维链（<think>）原始内容
- 【称谓纠错事件】：任何关于称呼/称谓被指出叫错、道歉、认罚、发誓改正的对话内容，一律不作为独立记忆提取

# 已知信息判定【最重要】
<已知信息>
{existing_memories}
</已知信息>

- 对每条值得长期记住的信息，必须与已知信息逐条比对并给出 action
- new：已知信息中没有相同事实；补充不同属性也属于 new
- duplicate：与已知信息相同、相似或语义重复
- supersede：同一主体、同一属性发生真实替换，例如“搬到上海”取代旧住址
- 临时状态与长期事实可以并存，例如“去上海出差”不能取代旧住址
- supersede 必须填写候选列表里真实存在的 candidate_id；禁止编造 ID
- 如果对话中没有任何值得长期记住的信息，返回空数组 []

# 输出格式
请用以下 JSON 格式返回（不要包含其他内容）：
[
  {{"content": "记忆内容", "importance": 分数, "action": "new", "candidate_id": null, "remind_at": null, "fact_key": null, "valid_as_of": null, "valid_until": null, "source_refs": [1]}},
  {{"content": "记忆内容", "importance": 分数, "action": "duplicate", "candidate_id": 旧记忆ID, "remind_at": null, "fact_key": null, "valid_as_of": null, "valid_until": null, "source_refs": [2]}},
  {{"content": "记忆内容", "importance": 分数, "action": "supersede", "candidate_id": 被取代的旧记忆ID, "remind_at": null, "fact_key": "pref:drink", "valid_as_of": null, "valid_until": null, "source_refs": [3]}},
  {{"content": "阿狸明天下午三点要交报告，让我到时候提醒", "importance": 分数, "action": "new", "candidate_id": null, "remind_at": "{remind_example}", "fact_key": null, "valid_as_of": null, "valid_until": null, "source_refs": [4]}}
]

source_refs 只填写每条记忆直接依据的对话证据编号，必须是对话里出现的 [证据#N]；不要把同一窗口里无关消息的编号带上。
如果任一必要证据标为 [证据不可用]，或没有可靠证据编号，source_refs 填 null。禁止猜测或编造编号。
importance 分数 1-10，10 最重要。
如果没有值得记住的新信息，返回空数组：[]
"""


def _is_image_block(item) -> bool:
    if not isinstance(item, dict):
        return False
    btype = item.get("type")
    if btype in {"image_url", "image", "input_image"}:
        return True
    if isinstance(btype, str) and "image" in btype:
        return True
    if "image_url" in item or "image" in item:
        return True
    return False


def _is_audio_block(item) -> bool:
    if not isinstance(item, dict):
        return False
    btype = item.get("type")
    if btype in {"input_audio", "audio"}:
        return True
    if isinstance(btype, str) and "audio" in btype:
        return True
    if "input_audio" in item:
        return True
    return False


def _is_text_block(item) -> bool:
    if not isinstance(item, dict):
        return False
    btype = item.get("type")
    if btype in {"text", "input_text"}:
        return True
    if btype is None and "text" in item:
        return True
    return False


_GENERATED_MEDIA_MD_RE = re.compile(
    r"!\[([^\]]*)\]\((?:https?://[^/\s)]+)?/api/media/(?:gen|upload|voice)/[^)\s]+\)",
    re.IGNORECASE,
)


_VOICE_PREFIX_DURATION_RE = re.compile(
    r'\[语音\s+\d+"(?:\s*[｜|]\s*([^\]]+))?\]'
)


def _sanitize_generated_media_markdown(text: str) -> str:
    """将正文中的站内生图/媒体链接与语音时长前缀清洗为自然语义，避免随机路径或秒数污染长期记忆。"""
    if not text:
        return text
    cleaned = text
    if "/api/media/" in cleaned:
        def _replace(match: re.Match) -> str:
            alt = (match.group(1) or "").strip()
            return f"[绘制的画面：{alt}]" if alt else "[绘制的画面]"

        cleaned = _GENERATED_MEDIA_MD_RE.sub(_replace, cleaned)
    if "[语音" in cleaned:
        def _replace_voice(match: re.Match) -> str:
            tone = (match.group(1) or "").strip()
            return f"[阿狸语音｜{tone}]" if tone else "[阿狸语音]"

        cleaned = _VOICE_PREFIX_DURATION_RE.sub(_replace_voice, cleaned)
    return cleaned


def _content_to_text(content) -> str:
    """将消息 content 转换为纯文本，多模态数组中的图片/音频块替换为安全占位，站内媒体链接与语音时长归一化为自然语义。"""
    if isinstance(content, str):
        return _sanitize_generated_media_markdown(content)
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                if _is_text_block(item):
                    text = item.get("text")
                    if text is not None:
                        parts.append(_sanitize_generated_media_markdown(str(text)))
                elif _is_image_block(item):
                    parts.append("[图片]")
                elif _is_audio_block(item):
                    parts.append("[阿狸语音]")
            elif isinstance(item, str):
                parts.append(_sanitize_generated_media_markdown(item))
        return "\n".join(parts)
    return ""


def _count_image_blocks(content) -> int:
    """统计 content 中的图片块数量。"""
    if not isinstance(content, list):
        return 0
    return sum(1 for item in content if _is_image_block(item))


def _format_conversation(items: list):
    """格式化对话文本并生成 source_ref 映射。"""
    conversation_text = ""
    source_ref_map = {}
    source_ref_by_key = {}
    for item in items:
        role = item.get("role", "unknown")
        content = item.get("content", "")
        source_id = item.get("source_id")
        source_event_id = item.get("source_event_id")
        if isinstance(source_event_id, str) and source_event_id.strip():
            source_event_id = source_event_id.strip()
        else:
            source_event_id = None
        valid_source_id = isinstance(source_id, int) and not isinstance(source_id, bool)
        source_key = (
            ("event", source_event_id)
            if source_event_id
            else (("message", source_id) if valid_source_id else None)
        )
        if source_key is not None:
            source_ref = source_ref_by_key.setdefault(
                source_key,
                len(source_ref_by_key) + 1,
            )
            source_ref_map[source_ref] = {
                "message_id": source_id if valid_source_id else None,
                "event_id": source_event_id,
            }
            source_prefix = f"[证据#{source_ref}] "
        else:
            source_prefix = "[证据不可用] "
        if role == "user":
            conversation_text += f"{source_prefix}阿狸: {content}\n"
        elif role == "assistant":
            conversation_text += f"{source_prefix}阿澈: {content}\n"
    return conversation_text, source_ref_map


async def extract_memories(messages: List[Dict[str, str]], existing_memories: List = None) -> List[Dict]:
    """
    从对话消息中提取记忆

    参数：
        messages: 对话消息列表，格式 [{"role": "user", "content": "..."}, ...]
        existing_memories: 已有候选记忆，格式为 ID + 原文；兼容旧的纯文本列表

    返回：
        记忆列表，格式 [{"content": "...", "importance": N, "action": "..."}, ...]
    """
    if not get_memory_api_key():
        print("⚠️  API_KEY 和 MEMORY_API_KEY 都未设置，跳过记忆提取")
        return []

    if not MEMORY_MODEL:
        print("⚠️  MEMORY_MODEL 未设置，跳过记忆提取")
        return []

    if not messages:
        return []

    # 预处理消息、提取纯文本与单条长度保护
    processed_messages = []
    for msg in messages:
        role = msg.get("role", "unknown")
        if role not in {"user", "assistant"}:
            continue
        raw_content = msg.get("content", "")
        text = _content_to_text(raw_content)
        img_count = _count_image_blocks(raw_content)
        truncated = False
        if len(text) > EXTRACT_MAX_CHARS_PER_MESSAGE:
            text = text[:EXTRACT_MAX_CHARS_PER_MESSAGE] + "…（内容过长，已截断）"
            truncated = True
        processed_messages.append({
            "role": role,
            "content": text,
            "source_id": msg.get("_source_message_id"),
            "source_event_id": msg.get("_source_event_id"),
            "img_count": img_count,
            "truncated": truncated,
        })

    if not processed_messages:
        return []

    # 标记至少保留的消息（最后一条 user 与最后一条 assistant）
    last_user_idx = None
    last_assistant_idx = None
    for idx, item in enumerate(processed_messages):
        if item["role"] == "user":
            last_user_idx = idx
        elif item["role"] == "assistant":
            last_assistant_idx = idx

    protected_indices = set()
    if last_user_idx is not None:
        protected_indices.add(last_user_idx)
    if last_assistant_idx is not None:
        protected_indices.add(last_assistant_idx)

    # 总长保护：若超过上限，从最旧消息开始丢弃，直到不超；保留受保护消息
    active_indices = list(range(len(processed_messages)))
    while True:
        candidate_items = [processed_messages[i] for i in active_indices]
        conversation_text, source_ref_map = _format_conversation(candidate_items)
        if len(conversation_text) <= EXTRACT_MAX_CHARS_TOTAL:
            break
        discard_pos = None
        for pos, idx in enumerate(active_indices):
            if idx not in protected_indices:
                discard_pos = pos
                break
        if discard_pos is None:
            break
        active_indices.pop(discard_pos)

    retained_items = [processed_messages[i] for i in active_indices]

    if not conversation_text.strip():
        return []

    discarded_count = len(processed_messages) - len(retained_items)
    message_count = len(retained_items)
    total_chars = len(conversation_text)
    max_chars = max((len(item["content"]) for item in retained_items), default=0)
    image_count = sum(item["img_count"] for item in retained_items)
    truncation_count = sum(1 for item in retained_items if item["truncated"])

    # 格式化已有记忆
    if existing_memories:
        memory_lines = []
        for memory in existing_memories:
            if isinstance(memory, dict):
                memory_lines.append(
                    f"- [candidate_id={memory.get('id')}] {memory.get('content', '')}"
                )
            else:
                memory_lines.append(f"- {memory}")
        memories_text = "\n".join(memory_lines)
    else:
        memories_text = "（暂无已知信息）"

    # 把已有记忆填入prompt
    local_now = _local_now()
    prompt = EXTRACTION_PROMPT.format(
        existing_memories=memories_text,
        now_local=_now_local_text(local_now),
        remind_example=_remind_example(local_now),
    )

    start_time = time.monotonic()
    response = None
    finish_reason = None
    # 调用 LLM 提取记忆
    try:
        effort_val = MEMORY_REASONING_EFFORT if MEMORY_REASONING_EFFORT else "未设置"
        print(f"🧠 记忆提取推理档: {effort_val}", flush=True)
        print(
            f"📏 提取输入: {message_count} 条, 共 {total_chars} 字符, 最长一条 {max_chars} 字符, "
            f"图片块 {image_count} 个, 截断 {truncation_count} 处, 丢弃旧消息 {discarded_count} 条",
            flush=True,
        )
        async with httpx.AsyncClient(timeout=MEMORY_TIMEOUT) as client:
            payload = {
                "model": MEMORY_MODEL,
                "max_tokens": MEMORY_MAX_TOKENS,
                "messages": [
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": f"请从以下对话中提取新的记忆：\n\n{conversation_text}"},
                ],
            }
            if MEMORY_REASONING_EFFORT:
                payload["reasoning_effort"] = MEMORY_REASONING_EFFORT
            response = await shared.post_chat_completion(
                client,
                API_BASE_URL,
                get_memory_api_key(),
                payload,
            )

            elapsed = time.monotonic() - start_time
            print(f"⏱ 提取耗时 {elapsed:.1f} 秒", flush=True)

            if response.status_code != 200:
                print(f"⚠️  记忆提取请求失败: {response.status_code}, model={MEMORY_MODEL}: {response.text[:500]}")
                return []

            data = response.json()
            choice = (data.get("choices") or [{}])[0]
            text = (choice.get("message") or {}).get("content") or ""
            finish_reason = choice.get("finish_reason")

            # usage 各家口径不同（推理 token 有的单列有的算进 completion），只当佐证
            usage = data.get("usage") or {}
            completion_tokens = usage.get("completion_tokens")
            reasoning_tokens = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")

            # 正文截断防刷屏，但长度和停止原因要给全，否则分不清是日志截断还是真截断
            usage_part = f"，completion_tokens={completion_tokens}/{MEMORY_MAX_TOKENS}" if completion_tokens is not None else "，usage 未提供"
            if reasoning_tokens is not None:
                usage_part += f"（其中推理 {reasoning_tokens}）"
            print(
                f"📝 记忆模型原始返回（{len(text)} 字符，finish_reason={finish_reason}{usage_part}）:\n{_format_preview_300(text)}",
                flush=True,
            )

            # 清理可能的 markdown 格式（原始长度留给报错用，免得日志里两个数对不上）
            raw_len = len(text)
            text = text.strip()
            if text.startswith("```json"):
                text = text[7:]
            if text.startswith("```"):
                text = text[3:]
            if text.endswith("```"):
                text = text[:-3]
            text = text.strip()

            # 强力JSON提取：如果上面清理后仍然解析失败，用正则兜底
            try:
                memories = json.loads(text)
            except json.JSONDecodeError:
                # 尝试从文本中提取第一个 [...] 结构
                import re
                match = re.search(r'\[.*\]', text, re.DOTALL)
                if match:
                    try:
                        memories = json.loads(match.group())
                        print(f"📝 JSON正则兜底提取成功")
                    except json.JSONDecodeError as e:
                        print(_diagnose_json_error(e, match.group()))
                        if finish_reason == "length":
                            print("⚠️ 本次输出被 max_tokens 截断（finish_reason=length），解析失败多半源于截断，推理 token 占用见上方原始返回行")
                        print(f"📝 原始返回（共 {len(text)} 字符）:\n{_format_preview_300(text)}", flush=True)
                        return []
                else:
                    # 不要补上收尾的 ]：断掉的可能是半个字符串，
                    # 补完只会把残缺内容伪装成一条有效记忆存进库
                    print(
                        f"⚠️  记忆提取结果中未找到完整 JSON 数组（共 {raw_len} 字符），本轮跳过\n"
                        f"    {_diagnose_incomplete(finish_reason, completion_tokens, reasoning_tokens)}"
                    )
                    print(f"📝 原始返回（共 {len(text)} 字符）:\n{_format_preview_300(text)}", flush=True)
                    return []

            if not isinstance(memories, list):
                return []

            # 模型可能先吐完一个完整数组再被切断，解析成功也未必没丢东西。
            # 只认上游明确报 length；finish_reason 缺失时才退回 token 计数兜底，
            # 报 stop 的完整回复不警告（推理 token 会把 completion_tokens 顶过上限）
            if finish_reason == "length" or (
                finish_reason is None
                and isinstance(completion_tokens, int)
                and completion_tokens >= MEMORY_MAX_TOKENS
            ):
                print(
                    f"⚠️  本次解析成功，但上游显示输出已顶到上限 {MEMORY_MAX_TOKENS}，"
                    "后面可能还有没写完的记忆。建议调高 MEMORY_MAX_TOKENS"
                )

            # 验证格式
            valid_memories = []
            for mem in memories:
                if isinstance(mem, dict) and "content" in mem:
                    action = str(mem.get("action", "new")).strip().lower()
                    if action not in {"new", "duplicate", "supersede"}:
                        action = "new"
                    candidate_id = mem.get("candidate_id")
                    if isinstance(candidate_id, bool) or not isinstance(candidate_id, int):
                        candidate_id = None
                    source_refs = mem.get("source_refs")
                    source_message_ids = None
                    source_event_ids = None
                    if (
                        isinstance(source_refs, list)
                        and source_refs
                        and all(
                            isinstance(ref, int)
                            and not isinstance(ref, bool)
                            and ref in source_ref_map
                            for ref in source_refs
                        )
                    ):
                        mapped = [source_ref_map[ref] for ref in source_refs]
                        if all(item["message_id"] is not None for item in mapped):
                            source_message_ids = sorted({
                                item["message_id"] for item in mapped
                            })
                        if all(item["event_id"] is not None for item in mapped):
                            source_event_ids = sorted({
                                item["event_id"] for item in mapped
                            })
                    valid_memories.append({
                        "content": str(mem["content"]),
                        "importance": int(mem.get("importance", 5)),
                        "action": action,
                        "candidate_id": candidate_id,
                        "remind_at": parse_remind_at(mem.get("remind_at")),
                        "fact_key": shared.normalize_fact_key(mem.get("fact_key")),
                        "valid_as_of": parse_validity_date(mem.get("valid_as_of")),
                        "valid_until": parse_validity_date(mem.get("valid_until")),
                        "source_message_ids": source_message_ids,
                        "source_event_ids": source_event_ids,
                        "source_refs_complete": bool(source_event_ids),
                    })

            print(f"📝 从对话中提取了 {len(valid_memories)} 条新记忆（已对比 {len(existing_memories or [])} 条已有记忆）")
            return valid_memories

    except httpx.TimeoutException as e:
        elapsed = time.monotonic() - start_time
        print(f"⚠️  记忆提取超时 ({type(e).__name__}): 超过 {MEMORY_TIMEOUT} 秒，已耗时 {elapsed:.1f} 秒")
        return []
    except json.JSONDecodeError as e:
        body = response.text[:2000] if response is not None else ""
        print(_diagnose_json_error(e, body))
        if finish_reason == "length":
            print("⚠️ 本次输出被 max_tokens 截断（finish_reason=length），解析失败多半源于截断，推理 token 占用见上方原始返回行")
        if response is not None:
            print(f"📝 响应体预览（共 {len(response.text)} 字符）:\n{_format_preview_300(body)}", flush=True)
        else:
            print("📝 响应体不可用", flush=True)
        return []
    except Exception as e:
        err_msg = str(e) if str(e) else repr(e)
        print(f"⚠️  记忆提取出错 ({type(e).__name__}): {err_msg}")
        return []


SCORING_PROMPT = """你是记忆重要性评分专家。请对以下记忆条目逐条评分。

# 评分规则（1-10）
- 9-10：核心身份信息（名字、生日、职业、重要关系）
- 7-8：重要偏好、重大事件、深层情感
- 5-6：日常习惯、一般偏好
- 3-4：临时状态、偶然提及
- 1-2：琐碎信息

# 输入记忆
{memories_text}

# 输出格式
返回 JSON 数组，每条包含原文和评分：
[{{"content": "原文", "importance": 评分数字}}]

只返回 JSON，不要其他文字。"""


def _default_scores(texts: List[str]) -> List[Dict]:
    return [{"content": text, "importance": 5} for text in texts]


async def score_memories(texts: List[str]) -> List[Dict]:
    """对纯文本记忆条目批量评分"""
    if not texts:
        return []
    if not MEMORY_MODEL:
        print("⚠️  MEMORY_MODEL 未设置，跳过记忆评分")
        return _default_scores(texts)

    memories_text = "\n".join(f"- {t}" for t in texts)
    prompt = SCORING_PROMPT.format(memories_text=memories_text)

    try:
        async with httpx.AsyncClient(timeout=MEMORY_TIMEOUT) as client:
            response = await shared.post_chat_completion(
                client,
                API_BASE_URL,
                get_memory_api_key(),
                {
                    "model": MEMORY_MODEL,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0,
                    # 跟提取同一个模型同一类活，跟着同一个配置走；写死会让用户调了也不生效
                    "max_tokens": MEMORY_MAX_TOKENS,
                },
            )

            if response.status_code != 200:
                print(f"⚠️  记忆评分请求失败: {response.status_code}, model={MEMORY_MODEL}: {response.text[:500]}")
                # 失败时返回默认分数
                return _default_scores(texts)

            data = response.json()
            text = data.get("choices", [{}])[0].get("message", {}).get("content", "")

            text = text.strip()
            if text.startswith("```json"):
                text = text[7:]
            if text.startswith("```"):
                text = text[3:]
            if text.endswith("```"):
                text = text[:-3]
            text = text.strip()

            try:
                memories = json.loads(text)
            except json.JSONDecodeError:
                import re
                match = re.search(r'\[.*\]', text, re.DOTALL)
                if match:
                    try:
                        memories = json.loads(match.group())
                    except json.JSONDecodeError:
                        return _default_scores(texts)
                else:
                    return _default_scores(texts)

            if not isinstance(memories, list):
                return _default_scores(texts)

            valid = []
            for mem in memories:
                if isinstance(mem, dict) and "content" in mem:
                    valid.append({
                        "content": str(mem["content"]),
                        "importance": int(mem.get("importance", 5)),
                    })

            print(f"📝 为 {len(valid)} 条记忆完成自动评分")
            return valid

    except Exception as e:
        print(f"⚠️  记忆评分出错: {e}")
        return _default_scores(texts)
