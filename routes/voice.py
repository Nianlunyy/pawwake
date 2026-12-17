"""轻量语音转写路由 —— 复用网关已有 Vertex/Gemini 凭据，不触碰记忆与主对话缓存。"""

import asyncio
import base64
import json
import os
import re

import httpx
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

import shared

router = APIRouter()

MAX_VOICE_AUDIO_BYTES = 2 * 1024 * 1024  # 2 MB 上限，保护 Render 512 MB 免费容器
VOICE_TRANSCRIBE_TIMEOUT = 25.0
DEFAULT_VOICE_STT_MODEL = "gemini-3-flash-preview"

VOICE_TRANSCRIBE_PROMPT = (
    "你是阿狸的语音转写助手。请仔细聆听这段来自阿狸的语音，完成两件事：\n"
    "1. 准确、自然地逐字转写阿狸说的话（保留口语习惯与标点，不要自行脑补未说的内容；听不清或纯静音填空字符串）。\n"
    "2. 用 2~8 个中文字简短概括阿狸说话时的语气或情绪状态（例如“语气轻快”、“带着笑意”、“有点疲惫、轻叹气”、“撒娇”、“平静”）；无明显情绪填空字符串。\n\n"
    "请严格只输出一个 JSON 对象，不要包含 Markdown 代码块或任何多余解释：\n"
    '{"transcript":"转写文字","tone":"简短语气"}'
)


def _mime_to_openai_audio_format(mime_type: str) -> str:
    m = str(mime_type or "").lower().strip()
    if "wav" in m:
        return "wav"
    if "mpeg" in m or "mp3" in m:
        return "mp3"
    return "wav"


def _parse_transcript_json(raw_text: str) -> tuple[str, str]:
    text = str(raw_text or "").strip()
    if not text:
        return "", ""

    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    candidate = fence.group(1).strip() if fence else text
    obj_match = re.search(r"\{[\s\S]*\}", candidate)
    if obj_match:
        try:
            parsed = json.loads(obj_match.group(0))
            if isinstance(parsed, dict):
                transcript = str(parsed.get("transcript") or parsed.get("text") or "").strip()
                tone = str(parsed.get("tone") or parsed.get("emotion") or "").strip()
                return transcript, tone
        except Exception:
            pass

    return candidate.strip('"\' '), ""


def _resolve_stt_model() -> str:
    """
    优先级：VOICE_STT_MODEL > 默认 gemini-3-flash-preview（与记忆/摘要的 3.5-flash-lite 拆开分桶，避免撞 429）。
    """
    configured = os.getenv("VOICE_STT_MODEL", "").strip()
    if configured:
        return configured
    return DEFAULT_VOICE_STT_MODEL


async def transcribe_audio_base64(
    audio_b64: str,
    mime_type: str = "audio/wav",
) -> tuple[str, str, str]:
    """Lightweight Flash STT helper. Returns `(transcript, tone, model)` or raises RuntimeError."""
    clean_b64 = str(audio_b64 or "").strip()
    if not clean_b64:
        raise RuntimeError("缺少 audio_base64")

    audio_format = _mime_to_openai_audio_format(mime_type)
    model = _resolve_stt_model()
    api_key = (shared.MEMORY_API_KEY or shared.API_KEY or "").strip()
    api_url = (shared.API_BASE_URL or "").strip()

    if not api_url:
        raise RuntimeError("网关未配置 API_BASE_URL")

    payload = {
        "model": model,
        "temperature": 0.1,
        "max_tokens": 512,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_audio",
                        "input_audio": {
                            "data": clean_b64,
                            "format": audio_format,
                        },
                    },
                    {
                        "type": "text",
                        "text": VOICE_TRANSCRIBE_PROMPT,
                    },
                ],
            }
        ],
    }

    last_error = ""
    async with httpx.AsyncClient(timeout=VOICE_TRANSCRIBE_TIMEOUT) as client:
        for attempt in range(2):
            try:
                resp = await shared.post_chat_completion(client, api_url, api_key, payload)
                if resp.status_code in (429, 503) and attempt == 0:
                    await asyncio.sleep(1.2)
                    continue
                if resp.status_code >= 400:
                    last_error = f"上游转写接口返回 HTTP {resp.status_code}"
                    break
                data = resp.json()
                raw_content = (
                    data.get("choices", [{}])[0]
                    .get("message", {})
                    .get("content", "")
                )
                if isinstance(raw_content, list):
                    raw_content = "".join(
                        str(part.get("text") or "")
                        for part in raw_content
                        if isinstance(part, dict)
                    )
                transcript, tone = _parse_transcript_json(str(raw_content))
                return transcript, tone, model
            except Exception as exc:
                last_error = str(exc)
                if attempt == 0:
                    await asyncio.sleep(0.8)

    raise RuntimeError(last_error or "语音转写失败")


@router.post("/api/voice/transcribe")
async def transcribe_voice(request: Request):
    """
    轻量语音转写接口（供 Cuplivo Worker 在未单独配置 Vertex/Gemini Key 时回退调用）：
    - 完全跳过记忆注入、对话落库与后台记忆提取，不污染长期记忆、不影响主对话缓存；
    - 优先使用 Flash 轻量模型，与主对话模型分桶以减少 429。
    """
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"success": False, "error": "请求 JSON 格式无效"}, status_code=400)

    audio_b64 = str(body.get("audio_base64") or "").strip()
    mime_type = str(body.get("mime_type") or "audio/wav").strip()
    duration = int(body.get("duration") or 0)

    if not audio_b64:
        return JSONResponse({"success": False, "error": "缺少 audio_base64"}, status_code=400)

    try:
        raw_bytes = base64.b64decode(audio_b64, validate=False)
    except Exception:
        return JSONResponse({"success": False, "error": "audio_base64 解码失败"}, status_code=400)

    if len(raw_bytes) == 0:
        return JSONResponse({"success": False, "error": "音频内容为空"}, status_code=400)
    if len(raw_bytes) > MAX_VOICE_AUDIO_BYTES:
        return JSONResponse({"success": False, "error": "单条语音不能超过 2 MB"}, status_code=413)

    if not (shared.API_BASE_URL or "").strip():
        return JSONResponse({"success": False, "error": "网关未配置 API_BASE_URL"}, status_code=500)

    try:
        transcript, tone, model = await transcribe_audio_base64(audio_b64, mime_type)
        return JSONResponse(
            {
                "success": True,
                "transcript": transcript,
                "tone": tone,
                "duration": max(0, duration),
                "model": model,
            }
        )
    except Exception as exc:
        return JSONResponse(
            {"success": False, "error": str(exc) or "语音转写失败"},
            status_code=502,
        )
