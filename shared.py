"""Shared configuration and mutable runtime state for Pawwake."""

import asyncio
import logging
import os
import weakref

from fastapi.templating import Jinja2Templates

logger = logging.getLogger(__name__)


def _parse_lines(value) -> list[str]:
    """Parse newline-separated Dashboard text into unique non-empty entries."""
    lines = []
    for raw_line in str(value or "").splitlines():
        line = raw_line.strip()
        if line and line not in lines:
            lines.append(line)
    return lines

# ============================================================
# 配置项 —— 全部从环境变量读取，部署时在云平台面板里设置
# ============================================================

# 你的 API Key（OpenRouter / OpenAI / 其他兼容服务）
API_KEY = os.getenv("API_KEY", "")

# API 地址（改这个就能切换不同的 LLM 服务商）
# OpenRouter: https://openrouter.ai/api/v1/chat/completions
# OpenAI:     https://api.openai.com/v1/chat/completions
# 本地 Ollama: http://localhost:11434/v1/chat/completions
API_BASE_URL = os.getenv("API_BASE_URL", "https://openrouter.ai/api/v1/chat/completions")

# 默认模型（如果客户端没指定就用这个；留空时要求客户端显式传 model）
DEFAULT_MODEL = os.getenv("DEFAULT_MODEL", "")

# 网关端口
PORT = int(os.getenv("PORT", "8080"))

# 网关访问密钥（强烈建议设置！）
# 设置后所有非公开 API 端点都需要 X-Gateway-Key 请求头。
# Dashboard 使用独立密码登录，不读取或保存网关密钥。
# 不设置则跳过 API 鉴权（兼容旧部署，仅建议内网环境使用）。
GATEWAY_SECRET = os.getenv("GATEWAY_SECRET", "")

# Dashboard 浏览器登录。SESSION_SECRET 需为稳定的 32 字符以上随机值，
# 用于签发 HttpOnly 会话 Cookie；修改它会让已有登录全部失效。
DASHBOARD_PASSWORD = os.getenv("DASHBOARD_PASSWORD", "")
SESSION_SECRET = os.getenv("SESSION_SECRET", "")
DASHBOARD_SESSION_SECONDS = 12 * 60 * 60
DASHBOARD_SESSION_COOKIE = "__Host-pawwake_dashboard_session"

# 数据库总开关只从部署环境读取。关闭时三个数据库能力开关统一失效，
# 恢复需修改环境变量并重启进程。
DATABASE_ENABLED = os.getenv("DATABASE_ENABLED", "true").lower() == "true"

# 记忆系统开关（只控制记忆能力；Dashboard 配置与分区缓存独立）
MEMORY_ENABLED = DATABASE_ENABLED and os.getenv("MEMORY_ENABLED", "false").lower() == "true"

# 每次注入的最大记忆条数
MAX_MEMORIES_INJECT = int(os.getenv("MAX_MEMORIES_INJECT", "15"))

# 同一记忆在分区 session 中的自动去重窗口。0 = 不保留 seen 去重状态。
MEMORY_SEEN_TTL_HOURS = max(
    0.0,
    float(os.getenv("MEMORY_SEEN_TTL_HOURS", "6")),
)

# 短期 seen 软降权系数（0 = 退回旧的硬屏蔽，(0, 1] = 仅对排序分乘以该系数沉到队尾，地板分按原分判定）
MEMORY_SOFT_SEEN_DECAY = max(
    0.0,
    min(1.0, float(os.getenv("MEMORY_SOFT_SEEN_DECAY", "0.15"))),
)

# 召回多路融合：是否开启 RRF（Reciprocal Rank Fusion），以及平滑常数 k
MEMORY_RRF_ENABLED = os.getenv("MEMORY_RRF_ENABLED", "true").lower() == "true"
MEMORY_RRF_K = max(1, int(os.getenv("MEMORY_RRF_K", "60")))

# 召回多样性去重（MMR/近重复过滤）相似度阈值；0 = 关闭
MEMORY_MMR_SIMILARITY_THRESHOLD = max(
    0.0,
    min(1.0, float(os.getenv("MEMORY_MMR_SIMILARITY_THRESHOLD", "0.72"))),
)

# 高频易变状态的有限 fact_key 白名单（严禁后台提取模型自由发散造词，白名单外一律丢弃置空）
ALLOWED_FACT_KEYS = frozenset({
    "state:health",         # 当前身体症状/健康/用药状态
    "state:sleep_schedule", # 当前作息与睡眠状态
    "state:mood_phase",     # 近期持续情绪阶段或压力源（非单句瞬时情绪）
    "state:work_focus",     # 当前主力工作/学习/项目重心
    "state:location_trip",  # 当前所在城市/居住/出差旅行状态
    "pref:diet",            # 当前饮食口味偏好或阶段性忌口
    "pref:drink",           # 当前常喝饮品偏好
    "pref:routine",         # 当前日常习惯/运动/娱乐追更偏好
    "plan:near_term",       # 近期明确推进中的计划或目标
    "relation:family_pet",  # 家人/宠物/身边重要人的当前近况
})


def normalize_fact_key(value) -> str | None:
    """校验并规范化 fact_key；非白名单值一律返回 None。"""
    if not isinstance(value, str):
        return None
    cleaned = value.strip().lower()
    if cleaned in ALLOWED_FACT_KEYS:
        return cleaned
    return None

# 原文召回完整覆盖提取证据时，是否跳过对应的一层碎片记忆。
MEMORY_SOURCE_DEDUPE_ENABLED = os.getenv(
    "MEMORY_SOURCE_DEDUPE_ENABLED", "false"
).lower() == "true"

# 分区模式自动注入的最大历史对话片段数。raw API 可逐请求覆盖。
MAX_CONVERSATIONS_INJECT = int(os.getenv("MAX_CONVERSATIONS_INJECT", "3"))

# 同一历史片段在分区模式中的自动去重窗口。0 = 不保留 seen 去重状态。
CONVERSATION_SEEN_TTL_HOURS = max(
    0.0,
    float(os.getenv("CONVERSATION_SEEN_TTL_HOURS", "6")),
)

# 轻消息门控：对纯寒暄/单字确认/纯表情标点跳过动态记忆与原文召回（到期提醒豁免）
TRIVIAL_MESSAGE_GATE_ENABLED = os.getenv(
    "TRIVIAL_MESSAGE_GATE_ENABLED", "true"
).lower() == "true"

# 末尾动态注入区（普通检索记忆 + 历史对话片段）合计字符硬上限；0 = 不限制。
# 常驻记忆（移入前缀缓存）与到期提醒不计入此预算。
DYNAMIC_INJECTION_BUDGET_CHARS = max(
    0,
    int(os.getenv("DYNAMIC_INJECTION_BUDGET_CHARS", "1200")),
)

# 后台异步重任务（记忆提取、向量补算、整理草稿）并发上限，防 Render 免费层 512MB 内存尖峰。
BACKGROUND_TASK_MAX_CONCURRENCY = max(
    1,
    int(os.getenv("BACKGROUND_TASK_MAX_CONCURRENCY", "2")),
)
_background_task_semaphores: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, tuple[int, asyncio.Semaphore]]" = weakref.WeakKeyDictionary()


def get_background_task_semaphore() -> asyncio.Semaphore:
    """获取当前事件循环绑定的后台重任务并发信号量。"""
    loop = asyncio.get_running_loop()
    limit = max(1, int(BACKGROUND_TASK_MAX_CONCURRENCY))
    cached = _background_task_semaphores.get(loop)
    if cached is not None and cached[0] == limit:
        return cached[1]
    sem = asyncio.Semaphore(limit)
    _background_task_semaphores[loop] = (limit, sem)
    return sem

# 记忆提取间隔（0 = 禁用自动提取，1 = 每轮提取，N = 每 N 轮提取一次）
MEMORY_EXTRACT_INTERVAL = int(os.getenv("MEMORY_EXTRACT_INTERVAL", "1"))

# 分区缓存
CACHE_PARTITION_ENABLED = DATABASE_ENABLED and os.getenv("CACHE_PARTITION_ENABLED", "false").lower() == "true"
CACHE_PARTITION_X = int(os.getenv("CACHE_PARTITION_X", "15"))
CACHE_SUMMARY_MODEL = os.getenv("CACHE_SUMMARY_MODEL", "")  # 留空=不生成摘要，轮转时A区直接滑出（纯轮转模式）
CACHE_SUMMARY_MAX_TOKENS = int(os.getenv("CACHE_SUMMARY_MAX_TOKENS", "2000"))  # 摘要输出上限，跟记忆提取的 MEMORY_MAX_TOKENS 各管各的。失败日志拿它当分母
CACHE_SUMMARY_BUDGET_CHARS = int(os.getenv("CACHE_SUMMARY_BUDGET_CHARS", "8000"))  # 摘要区总字符预算，超过才折叠最旧的段；0=不折叠（旧行为）
CACHE_PARTITION_TRIGGER = os.getenv("CACHE_PARTITION_TRIGGER", "rounds")  # rounds=按轮次 | time=按时间窗口
CACHE_PARTITION_WINDOW = int(os.getenv("CACHE_PARTITION_WINDOW", "30"))  # 时间窗口（分钟），仅 trigger=time 时生效
CACHE_TTL = os.getenv("CACHE_TTL", "5m")  # 缓存TTL：5m(默认) | 1h。1h写入费2x(5m是1.25x)读都0.1x，消息间隔常超5分钟的慢聊场景1h更划算
PARTITION_SESSION_ID = os.getenv("PARTITION_SESSION_ID", "")


def make_cache_control() -> dict:
    """构造cache_control块。CACHE_TTL=1h时显式带ttl字段，其余值不带（上游默认5m）"""
    if CACHE_TTL == "1h":
        return {"type": "ephemeral", "ttl": "1h"}
    return {"type": "ephemeral"}

def get_active_session_id() -> str:
    return PARTITION_SESSION_ID


def memory_injection_enabled() -> bool:
    return MEMORY_ENABLED and MAX_MEMORIES_INJECT > 0


def conversation_persistence_enabled() -> bool:
    """记忆、分区或对话召回任一开启时都需要保留历史。"""
    return DATABASE_ENABLED and (
        MEMORY_ENABLED or CACHE_PARTITION_ENABLED or CONVERSATION_RECALL_ENABLED
    )


def _api_failure(message: str, **extra) -> dict:
    """记录当前意外异常，对外只返回固定文案。"""
    logger.exception("API operation failed: %s", message)
    return {"error": message, **extra}

# 时区偏移（小时），用于记忆注入时的日期显示，默认 UTC+8
TIMEZONE_HOURS = int(os.getenv("TIMEZONE_HOURS", "8"))

# 数据库检索与向量能力同样属于可热更新运行态，统一从 shared 读取。
EMBEDDING_API_KEY = os.getenv("EMBEDDING_API_KEY", "")
EMBEDDING_BASE_URL = os.getenv("EMBEDDING_BASE_URL", "https://api.openai.com/v1")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "256"))
MEMORY_VECTOR_ENABLED = os.getenv("MEMORY_VECTOR_ENABLED", "false").lower() == "true"
CONVERSATION_RECALL_ENABLED = DATABASE_ENABLED and os.getenv(
    "CONVERSATION_RECALL_ENABLED", "false"
).lower() == "true"
READ_MEMORY_SOURCE_ENABLED = MEMORY_ENABLED and os.getenv(
    "READ_MEMORY_SOURCE_ENABLED", "true"
).lower() in ("1", "true", "yes")
CONVERSATION_MIN_SCORE_THRESHOLD = float(
    os.getenv("CONVERSATION_MIN_SCORE_THRESHOLD", "0.7")
)
CONVERSATION_HW_KEYWORD = float(os.getenv("CONVERSATION_HW_KEYWORD", "0.45"))
CONVERSATION_HW_SEMANTIC = float(os.getenv("CONVERSATION_HW_SEMANTIC", "0.35"))
CONVERSATION_HW_RECENCY = float(os.getenv("CONVERSATION_HW_RECENCY", "0.2"))
WEIGHT_KEYWORD = float(os.getenv("WEIGHT_KEYWORD", "0.5"))
WEIGHT_IMPORTANCE = float(os.getenv("WEIGHT_IMPORTANCE", "0.3"))
WEIGHT_RECENCY = float(os.getenv("WEIGHT_RECENCY", "0.2"))
MIN_SCORE_THRESHOLD = float(os.getenv("MIN_SCORE_THRESHOLD", "0.15"))
MEMORY_HW_KEYWORD = float(os.getenv("MEMORY_HW_KEYWORD", "0.35"))
MEMORY_HW_SEMANTIC = float(os.getenv("MEMORY_HW_SEMANTIC", "0.35"))
MEMORY_HW_IMPORTANCE = float(os.getenv("MEMORY_HW_IMPORTANCE", "0.15"))
MEMORY_HW_RECENCY = float(os.getenv("MEMORY_HW_RECENCY", "0.15"))
MEMORY_SEMANTIC_THRESHOLD = float(os.getenv("MEMORY_SEMANTIC_THRESHOLD", "0.7"))

# Dashboard 专名表：记忆与对话搜索共用，不动态修改 jieba 词典。
MEMORY_PHRASES = []

# 记忆与对话各自控制是否重排，共用一套 Jev 连接与模型。
MEMORY_RERANK_ENABLED = os.getenv("MEMORY_RERANK_ENABLED", "false").lower() == "true"
CONVERSATION_RERANK_ENABLED = os.getenv(
    "CONVERSATION_RERANK_ENABLED", "false"
).lower() == "true"
RERANK_MODEL = os.getenv("RERANK_MODEL", "").strip()
RERANK_BASE_URL = os.getenv("RERANK_BASE_URL", "").strip()
RERANK_API_KEY = os.getenv("RERANK_API_KEY", "").strip()

# 非分区模式没有稳定 session 历史，保留进程内提取计数。
_nonpartition_round_counter = 0

# 自主唤醒（Autonomous Heartbeat）配置
HEARTBEAT_ENABLED = DATABASE_ENABLED and os.getenv("HEARTBEAT_ENABLED", "false").lower() == "true"
HEARTBEAT_SESSION_ID = os.getenv("HEARTBEAT_SESSION_ID", "")
HEARTBEAT_QUIET_START = os.getenv("HEARTBEAT_QUIET_START", "00:00")
HEARTBEAT_QUIET_END = os.getenv("HEARTBEAT_QUIET_END", "08:00")
HEARTBEAT_MAX_UNREAD = max(1, int(os.getenv("HEARTBEAT_MAX_UNREAD", "5")))
HEARTBEAT_BASE_COOLDOWN_MINUTES = max(1, int(os.getenv("HEARTBEAT_BASE_COOLDOWN_MINUTES", "45")))
HEARTBEAT_WEATHER_CITY = os.getenv("HEARTBEAT_WEATHER_CITY", "南京")
HEARTBEAT_WEATHER_LAT = float(os.getenv("HEARTBEAT_WEATHER_LAT", "32.0603"))
HEARTBEAT_WEATHER_LON = float(os.getenv("HEARTBEAT_WEATHER_LON", "118.7969"))
HEARTBEAT_SURF_DAILY_LIMIT = max(0, int(os.getenv("HEARTBEAT_SURF_DAILY_LIMIT", "2")))
HEARTBEAT_SURF_MAX_STEPS = max(2, int(os.getenv("HEARTBEAT_SURF_MAX_STEPS", "5")))
HEARTBEAT_DIARY_ENABLED = os.getenv("HEARTBEAT_DIARY_ENABLED", "true").lower() == "true"
HEARTBEAT_DIARY_DAILY_LIMIT = max(0, min(10, int(os.getenv("HEARTBEAT_DIARY_DAILY_LIMIT", "2"))))
# 思考等级标准化与排序工具（供主聊天、AGY、心跳共用）
THINKING_LEVEL_ORDER = {
    "minimal": 0,
    "low": 1,
    "medium": 2,
    "high": 3,
    "xhigh": 4,
}


def normalize_thinking_level(value) -> str:
    """将思考等级归一化为标准值（minimal/low/medium/high/xhigh），非法或空值返回空串。"""
    if value is None:
        return ""
    raw = str(value).strip().lower()
    if raw in ("x-high", "x_high", "xhigh"):
        return "xhigh"
    return raw if raw in THINKING_LEVEL_ORDER else ""


def cap_thinking_level(level, max_level) -> str:
    """按思考等级上限封顶（仅在超过上限时下调，不会抬高原本更低的档位）。"""
    eff = normalize_thinking_level(level)
    if not eff:
        return ""
    cap = normalize_thinking_level(max_level)
    if not cap:
        return eff
    if THINKING_LEVEL_ORDER[eff] > THINKING_LEVEL_ORDER[cap]:
        return cap
    return eff


# 运行期记录上游明确返回 400 不支持 xhigh 的模型集合，避免后续每轮重复报错或破坏前缀缓存
XHIGH_UNSUPPORTED_MODELS: set[str] = set()


def _normalize_model_cache_key(model: str | None) -> str:
    raw = str(model or "").strip().lower()
    if raw.startswith("google/"):
        raw = raw[len("google/"):]
    return raw


def is_xhigh_unsupported_model(model: str | None) -> bool:
    key = _normalize_model_cache_key(model)
    return bool(key and key in XHIGH_UNSUPPORTED_MODELS)


def mark_xhigh_unsupported_model(model: str | None) -> None:
    key = _normalize_model_cache_key(model)
    if key:
        XHIGH_UNSUPPORTED_MODELS.add(key)


# 心跳思考等级上限（留空表示跟随主对话不封顶；可设 low/medium/high/xhigh）
HEARTBEAT_MAX_THINKING_LEVEL = normalize_thinking_level(
    os.getenv("HEARTBEAT_MAX_THINKING_LEVEL", "")
)
# 心跳自发回忆漂移（Perception）触发概率（默认 0.18，控制在 15%~20%；0 = 关闭）
HEARTBEAT_PERCEPTION_PROBABILITY = max(
    0.0,
    min(1.0, float(os.getenv("HEARTBEAT_PERCEPTION_PROBABILITY", "0.18"))),
)
CUPLIVO_ORIGIN = os.getenv("CUPLIVO_ORIGIN", "").strip().rstrip("/")
HEARTBEAT_TOOL_CONFIG: dict = {}


def resolve_heartbeat_session_id() -> str:
    """解析自主唤醒锁定的唯一主会话 ID（优先显式配置，否则沿用活跃分区会话）。"""
    return (HEARTBEAT_SESSION_ID or "").strip() or get_active_session_id()

# 强制流式传输（部分客户端不发stream=true导致thinking数据丢失，开启后强制所有请求走流式）
FORCE_STREAM = os.getenv("FORCE_STREAM", "false").lower() == "true"

# 推理/思维链参数（部分客户端走网关时不会自动添加reasoning参数，导致上游不返回thinking数据）
# 设为 low/medium/high/xhigh 会在转发请求时注入 reasoning_effort / thinking_level 参数
REASONING_EFFORT = normalize_thinking_level(os.getenv("REASONING_EFFORT", ""))

# 记忆模型专用 API Key（不设则回退到主 API_KEY）
# 适用于中转站按模型分组、不同模型需要不同 Key 的场景
MEMORY_API_KEY = os.getenv("MEMORY_API_KEY", "")

# 小红书网页版 Cookie（含 a1= 字段），用于读取分享的小红书笔记
XHS_COOKIE = os.getenv("XHS_COOKIE", "").strip()

SETTINGS_TYPES = {
    "API_BASE_URL": str,
    "API_KEY": str,
    "DEFAULT_MODEL": str,
    "MEMORY_API_KEY": str,
    "MEMORY_ENABLED": lambda value: _parse_bool(value),
    "MAX_MEMORIES_INJECT": int,
    "MEMORY_SEEN_TTL_HOURS": lambda value: max(0.0, float(value)),
    "MEMORY_SOFT_SEEN_DECAY": lambda value: max(0.0, min(1.0, float(value))),
    "MEMORY_RRF_ENABLED": lambda value: _parse_bool(value),
    "MEMORY_RRF_K": lambda value: max(1, int(value)),
    "MEMORY_MMR_SIMILARITY_THRESHOLD": lambda value: max(0.0, min(1.0, float(value))),
    "MEMORY_SOURCE_DEDUPE_ENABLED": lambda value: _parse_bool(value),
    "MAX_CONVERSATIONS_INJECT": int,
    "CONVERSATION_SEEN_TTL_HOURS": lambda value: max(0.0, float(value)),
    "TRIVIAL_MESSAGE_GATE_ENABLED": lambda value: _parse_bool(value),
    "DYNAMIC_INJECTION_BUDGET_CHARS": lambda value: max(0, int(value)),
    "MEMORY_EXTRACT_INTERVAL": int,
    "CACHE_PARTITION_ENABLED": lambda value: _parse_bool(value),
    "CACHE_PARTITION_X": int,
    "CACHE_PARTITION_TRIGGER": str,
    "CACHE_PARTITION_WINDOW": int,
    "CACHE_SUMMARY_MODEL": str,
    "CACHE_SUMMARY_BUDGET_CHARS": lambda value: max(0, int(value)),
    "CACHE_TTL": str,
    "FORCE_STREAM": lambda value: _parse_bool(value),
    "REASONING_EFFORT": normalize_thinking_level,
    "EMBEDDING_API_KEY": str,
    "EMBEDDING_BASE_URL": str,
    "EMBEDDING_MODEL": str,
    "EMBEDDING_DIM": int,
    "MIN_SCORE_THRESHOLD": float,
    "MEMORY_VECTOR_ENABLED": lambda value: _parse_bool(value),
    "CONVERSATION_RECALL_ENABLED": lambda value: _parse_bool(value),
    "CONVERSATION_MIN_SCORE_THRESHOLD": float,
    "CONVERSATION_HW_KEYWORD": float,
    "CONVERSATION_HW_SEMANTIC": float,
    "CONVERSATION_HW_RECENCY": float,
    "MEMORY_HW_KEYWORD": float,
    "MEMORY_HW_SEMANTIC": float,
    "MEMORY_HW_IMPORTANCE": float,
    "MEMORY_HW_RECENCY": float,
    "MEMORY_SEMANTIC_THRESHOLD": float,
    "MEMORY_PHRASES": _parse_lines,
    "MEMORY_RERANK_ENABLED": lambda value: _parse_bool(value),
    "CONVERSATION_RERANK_ENABLED": lambda value: _parse_bool(value),
    "RERANK_MODEL": lambda value: str(value).strip(),
    "RERANK_BASE_URL": lambda value: str(value).strip(),
    "RERANK_API_KEY": lambda value: str(value).strip(),
    "HEARTBEAT_ENABLED": lambda value: _parse_bool(value),
    "HEARTBEAT_SESSION_ID": lambda value: str(value).strip(),
    "HEARTBEAT_QUIET_START": lambda value: str(value).strip() or "00:00",
    "HEARTBEAT_QUIET_END": lambda value: str(value).strip() or "08:00",
    "HEARTBEAT_MAX_UNREAD": lambda value: max(1, min(20, int(value))),
    "HEARTBEAT_BASE_COOLDOWN_MINUTES": lambda value: max(1, min(1440, int(value))),
    "HEARTBEAT_WEATHER_CITY": lambda value: str(value).strip(),
    "HEARTBEAT_SURF_DAILY_LIMIT": lambda value: max(0, min(10, int(value))),
    "HEARTBEAT_SURF_MAX_STEPS": lambda value: max(2, min(10, int(value))),
    "HEARTBEAT_DIARY_ENABLED": lambda value: _parse_bool(value),
    "HEARTBEAT_DIARY_DAILY_LIMIT": lambda value: max(0, min(10, int(value))),
    "HEARTBEAT_MAX_THINKING_LEVEL": normalize_thinking_level,
    "HEARTBEAT_PERCEPTION_PROBABILITY": lambda value: max(0.0, min(1.0, float(value))),
    "XHS_COOKIE": lambda value: str(value).strip(),
}
SETTINGS_ALLOW_EMPTY = {
    "CACHE_SUMMARY_MODEL", "DEFAULT_MODEL", "MEMORY_API_KEY", "MEMORY_PHRASES",
    "RERANK_MODEL", "RERANK_BASE_URL", "RERANK_API_KEY",
    "REASONING_EFFORT",
    "HEARTBEAT_SESSION_ID", "HEARTBEAT_WEATHER_CITY", "HEARTBEAT_MAX_THINKING_LEVEL",
    "XHS_COOKIE",
}


def get_memory_api_key() -> str:
    return MEMORY_API_KEY or API_KEY


# ---- Vertex AI 动态令牌获取（带缓存）----
import time as _time
_cached_vertex_token = None
_cached_vertex_token_expiry = 0

def get_vertex_access_token() -> str:
    global _cached_vertex_token, _cached_vertex_token_expiry
    if _cached_vertex_token and _time.time() < _cached_vertex_token_expiry - 60:
        return _cached_vertex_token
    import json as _json
    import google.auth
    from google.oauth2 import service_account
    from google.auth.transport.requests import Request as GoogleAuthRequest

    sa_json_str = os.getenv("GCP_SERVICE_ACCOUNT_JSON")
    if sa_json_str:
        info = _json.loads(sa_json_str)
        credentials = service_account.Credentials.from_service_account_info(
            info, scopes=["https://www.googleapis.com/auth/cloud-platform"]
        )
    else:
        credentials, _ = google.auth.default(
            scopes=["https://www.googleapis.com/auth/cloud-platform"]
        )

    credentials.refresh(GoogleAuthRequest())

    _cached_vertex_token = credentials.token
    _cached_vertex_token_expiry = (
        credentials.expiry.timestamp() if credentials.expiry else _time.time() + 50 * 60
    )
    return _cached_vertex_token


def is_vertex_endpoint() -> bool:
    """判断当前 API_BASE_URL 是否指向 Vertex AI。"""
    return "aiplatform.googleapis.com" in API_BASE_URL

def sync_memory_extractor_config():
    """把配置推给 memory_extractor：它在 import 时就把这几个读成了自己的模块级全局，
    之后改 os.environ 或 main 的 globals 都够不着，面板换了模型/换了 key，提取那边
    还拿启动时那份跑。数据库恢复完和面板保存完各调一次。
    MEMORY_MODEL 留空时保持停用，不能沿用热更新前的旧模型。"""
    import memory_extractor as _me_mod
    _me_mod.API_KEY = API_KEY
    _me_mod.API_BASE_URL = API_BASE_URL
    _me_mod.MEMORY_API_KEY = MEMORY_API_KEY
    _me_mod.MEMORY_MODEL = os.environ.get("MEMORY_MODEL", "")

# 额外的请求头（有些 API 需要，比如 OpenRouter 需要 Referer）
EXTRA_REFERER = os.getenv("EXTRA_REFERER", "https://github.com/garan0613/pawwake")
EXTRA_TITLE = os.getenv("EXTRA_TITLE", "Pawwake")


def build_chat_completion_headers(url, api_key):
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if "openrouter" in url:
        headers["HTTP-Referer"] = EXTRA_REFERER
        headers["X-Title"] = EXTRA_TITLE
    return headers


async def post_chat_completion(client, url, api_key, payload):
    headers = build_chat_completion_headers(url, api_key)
    req_payload = dict(payload)
    if is_vertex_endpoint():
        try:
            fresh_token = get_vertex_access_token()
            headers["Authorization"] = f"Bearer {fresh_token}"
        except Exception as e:
            print(f"⚠️ Vertex Token 获取失败: {e}")
        model = req_payload.get("model", "")
        if model and "/" not in model:
            req_payload["model"] = f"google/{model}"
    return await client.post(url, headers=headers, json=req_payload)


# ============================================================
# 人设加载
# ============================================================

def load_system_prompt():
    """从 system_prompt.txt 文件读取人设内容"""
    prompt_path = os.path.join(os.path.dirname(__file__), "system_prompt.txt")
    try:
        with open(prompt_path, "r", encoding="utf-8") as f:
            content = f.read().strip()
            if content:
                return content
    except FileNotFoundError:
        pass
    print("ℹ️  未找到 system_prompt.txt 或文件为空，将不注入 system prompt")
    return ""


SYSTEM_PROMPT = load_system_prompt()
_DEFAULT_SYSTEM_PROMPT = SYSTEM_PROMPT  # 保留文件原始版本
if SYSTEM_PROMPT:
    print(f"✅ 人设已加载，长度：{len(SYSTEM_PROMPT)} 字符")
else:
    print("ℹ️  无人设，纯转发模式")

# System Prompt 缓存（支持设置面板热更新）
_cached_system_prompt = None
_cached_system_prompt_loaded = False

async def get_system_prompt() -> str:
    """获取 system prompt（数据库优先，fallback 到文件）"""
    global _cached_system_prompt, _cached_system_prompt_loaded
    if not DATABASE_ENABLED:
        return _DEFAULT_SYSTEM_PROMPT or ""
    if _cached_system_prompt_loaded:
        return _cached_system_prompt or ""
    try:
        from db import core as db_core
        db_prompt = await db_core.get_gateway_config("systemPrompt", "")
        if db_prompt:
            _cached_system_prompt = db_prompt
            prompt_source = "Dashboard DB"
        else:
            _cached_system_prompt = _DEFAULT_SYSTEM_PROMPT
            prompt_source = "system_prompt.txt 默认值"
        _cached_system_prompt_loaded = True
        print(f"📝 System Prompt 已解析: source={prompt_source}, length={len(_cached_system_prompt or '')}")
        return _cached_system_prompt or ""
    except Exception as e:
        # DB 短暂故障时用文件默认值完成当前请求，不缓存失败结果，
        # 让后续请求能在 DB 恢复后自动重试 Dashboard 人设。
        print(f"⚠️  读取 Dashboard System Prompt 失败，本次使用文件默认值: {e}")
        return _DEFAULT_SYSTEM_PROMPT or ""

def invalidate_system_prompt_cache():
    """清除 system prompt 缓存（设置面板更新后调用）"""
    global _cached_system_prompt, _cached_system_prompt_loaded
    _cached_system_prompt = None
    _cached_system_prompt_loaded = False




def _parse_bool(val, fallback=False) -> bool:
    """解析布尔值（兼容字符串/布尔/None）"""
    if val is None:
        return fallback
    if isinstance(val, bool):
        return val
    return str(val).lower() in ("true", "1", "yes")


templates = Jinja2Templates(directory="templates")
