"""Dashboard pages, model listing, and runtime settings."""

import os
import re
import secrets
import logging
from urllib.parse import parse_qs, urlsplit, urlunsplit

import httpx
from fastapi import APIRouter, Depends, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse

import auth
import recall_rerank
import shared
import xhs_client
from db import core as db_core
from db import search as db_search
from routes.memories import start_memory_embedding_backfill

router = APIRouter()
settings_router = APIRouter()
_MASKED_KEYS = {"API_KEY", "EMBEDDING_API_KEY", "MEMORY_API_KEY", "RERANK_API_KEY", "XHS_COOKIE"}
logger = logging.getLogger(__name__)

@router.get("/dashboard/login", response_class=HTMLResponse)
async def dashboard_login_page(request: Request):
    """Dashboard 独立登录页，网关主密钥不进入浏览器。"""
    if auth.valid_dashboard_session(request.cookies.get(shared.DASHBOARD_SESSION_COOKIE, "")):
        return RedirectResponse(url="/dashboard", status_code=303)
    configured = auth.dashboard_auth_ready()
    return shared.templates.TemplateResponse(
        request,
        "login.html",
        {
            "error": None,
            "config_error": None if configured else "请先设置 DASHBOARD_PASSWORD 和至少 32 字符的 SESSION_SECRET。",
        },
        status_code=200 if configured else 503,
        headers={"Cache-Control": "no-store"},
    )


@router.post("/dashboard/login", response_class=HTMLResponse)
async def dashboard_login(request: Request):
    """校验 Dashboard 密码并签发短期 HttpOnly Cookie。"""
    if not auth.dashboard_auth_ready():
        return shared.templates.TemplateResponse(
            request,
            "login.html",
            {
                "error": None,
                "config_error": "请先设置 DASHBOARD_PASSWORD 和至少 32 字符的 SESSION_SECRET。",
            },
            status_code=503,
            headers={"Cache-Control": "no-store"},
        )

    body = await request.body()
    fields = parse_qs(body[:4096].decode("utf-8", errors="replace"))
    password = fields.get("password", [""])[0]
    if len(body) > 4096 or not secrets.compare_digest(
        password.encode("utf-8"),
        shared.DASHBOARD_PASSWORD.encode("utf-8"),
    ):
        return shared.templates.TemplateResponse(
            request,
            "login.html",
            {"error": "密码不正确。", "config_error": None},
            status_code=401,
            headers={"Cache-Control": "no-store"},
        )

    response = RedirectResponse(url="/dashboard", status_code=303)
    response.set_cookie(
        shared.DASHBOARD_SESSION_COOKIE,
        auth.make_dashboard_session(),
        max_age=shared.DASHBOARD_SESSION_SECONDS,
        path="/",
        secure=True,
        httponly=True,
        samesite="strict",
    )
    response.headers["Cache-Control"] = "no-store"
    return response


@router.post("/dashboard/logout")
async def dashboard_logout():
    response = RedirectResponse(url="/dashboard/login", status_code=303)
    response.delete_cookie(
        shared.DASHBOARD_SESSION_COOKIE,
        path="/",
        secure=True,
        httponly=True,
        samesite="strict",
    )
    response.headers["Cache-Control"] = "no-store"
    return response


@router.get("/dashboard", response_class=HTMLResponse)
async def dashboard_page(request: Request):
    """Dashboard - 整合的记忆管理界面"""
    if not shared.DATABASE_ENABLED:
        return shared.templates.TemplateResponse(
            request,
            "database_disabled.html",
            status_code=503,
            headers={"Cache-Control": "no-store"},
        )
    return shared.templates.TemplateResponse(
        request,
        "dashboard.html",
        {"memory_enabled": shared.MEMORY_ENABLED},
    )



# ============================================================
# 模型列表 API（/api/models）
# 设置面板的 combo-box 用，根据 API_BASE_URL 自动适配
# ============================================================

def _google_model_sort_key(model):
    """Put versioned Gemini models first, newest major/minor version first."""
    model_id = model.get("id", "")
    match = re.search(r"(?:^|/)gemini-(\d+)(?:\.(\d+))?", model_id)
    if not match:
        return (1, 0, 0, model_id)
    return (0, -int(match.group(1)), -int(match.group(2) or 0), model_id)


def _openai_models_url(api_base_url):
    """Derive the sibling models endpoint from an OpenAI-compatible API URL."""
    try:
        parsed = urlsplit(api_base_url)
    except ValueError:
        return None
    if not parsed.scheme or not parsed.netloc:
        return None
    path = parsed.path.rstrip("/")
    if path.endswith("/chat/completions"):
        path = path[:-len("/chat/completions")]
    if not path.endswith("/models"):
        path += "/models"
    return urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))

@settings_router.get("/api/models")
async def get_models():
    """获取可用模型列表（根据 API_BASE_URL 自动适配）"""
    try:
        hostname = urlsplit(shared.API_BASE_URL).hostname
    except ValueError:
        hostname = None
    is_google = hostname == "generativelanguage.googleapis.com"

    try:
        if shared.is_vertex_endpoint():
            return {"models": [], "total": 0, "provider": "vertex", "note": "Vertex AI 暂不支持动态拉取模型列表，请手动输入模型名"}
        if is_google:
            async with httpx.AsyncClient(timeout=30) as client:
                response = await client.get(
                    "https://generativelanguage.googleapis.com/v1beta/models",
                    params={"key": shared.API_KEY, "pageSize": 1000},
                )
                if response.status_code == 200:
                    data = response.json()
                    models = data.get("models", [])
                    simplified = []
                    for m in models:
                        full_name = m.get("name", "")
                        model_id = full_name.replace("models/", "") if full_name.startswith("models/") else full_name
                        display_name = m.get("displayName", model_id)
                        supported_methods = m.get("supportedGenerationMethods", [])
                        if "generateContent" in supported_methods:
                            simplified.append({"id": model_id, "name": display_name, "context_length": m.get("inputTokenLimit"), "output_limit": m.get("outputTokenLimit")})
                    simplified.sort(key=_google_model_sort_key)
                    return {"models": simplified, "total": len(simplified), "provider": "google"}
                else:
                    print(f"[get_models] Google API 返回 {response.status_code}: {response.text}")
                    return {"error": f"Google API 返回 {response.status_code}", "models": [], "provider": "google"}

        else:
            models_url = _openai_models_url(shared.API_BASE_URL)
            if not models_url:
                return {"models": [], "total": 0, "provider": "unknown", "note": "API 地址无效，请手动输入模型名"}
            async with httpx.AsyncClient(timeout=30) as client:
                response = await client.get(
                    models_url,
                    headers={"Authorization": f"Bearer {shared.API_KEY}"}
                )
                if response.status_code == 200:
                    data = response.json()
                    models = data.get("data", [])
                    simplified = [
                        {
                            "id": m.get("id", ""),
                            "name": m.get("name") or m.get("id", ""),
                            "context_length": m.get("context_length"),
                        }
                        for m in models
                        if m.get("id")
                    ]
                    simplified.sort(key=lambda x: x.get("id", ""))
                    return {"models": simplified, "total": len(simplified), "provider": "openai-compatible"}
                print(f"[get_models] OpenAI-compatible API 返回 {response.status_code}: {response.text}")
                return {"error": f"OpenAI-compatible API 返回 {response.status_code}", "models": [], "provider": "openai-compatible"}

    except Exception:
        return shared._api_failure("加载模型列表失败", models=[])


# ============================================================
# 高级设置面板 API（/api/settings）
# Dashboard 前端设置面板用，管理所有运行时可调配置
# ============================================================

def _mask_key(key_value: str) -> str:
    """API Key 打码：只露前5位和后4位"""
    if not key_value:
        return ""
    if len(key_value) < 10:
        return "****"
    return key_value[:5] + "****" + key_value[-4:]


def _is_masked(value: str) -> bool:
    """判断值是否是打码值（用户没改过）"""
    return "****" in str(value)


@settings_router.get(
    "/api/settings",
    dependencies=[Depends(auth.require_database_enabled)],
)
async def get_settings():
    """获取高级设置（数据库优先，fallback 到环境变量/运行时默认值）"""
    try:
        db = await db_core.get_all_gateway_config()

        settings = {
            key: parser(db[key]) if db.get(key) else getattr(shared, key)
            for key, parser in shared.SETTINGS_TYPES.items()
        }
        settings["MEMORY_PHRASES"] = "\n".join(settings["MEMORY_PHRASES"])
        for key in _MASKED_KEYS:
            settings[key] = _mask_key(settings[key])
        settings["MEMORY_MODEL"] = db.get("MEMORY_MODEL") or os.environ.get("MEMORY_MODEL", "")
        settings["systemPrompt"] = db.get("systemPrompt") or shared._DEFAULT_SYSTEM_PROMPT or ""
        try:
            vector_dimensions = await db_core.get_vector_dimensions()
        except Exception:
            vector_dimensions = {}
        try:
            vector_presence = await db_core.get_embedding_vector_presence()
        except Exception:
            vector_presence = None

        return {
            "status": "ok",
            "settings": settings,
            "vector_dimensions": vector_dimensions,
            "vector_presence": vector_presence,
            "embedding_state": db_search.embedding_status(),
        }
    except Exception:
        return shared._api_failure("加载设置失败")


@settings_router.put(
    "/api/settings",
    dependencies=[Depends(auth.require_database_enabled)],
)
async def save_settings(request: Request):
    """保存高级设置（写入数据库 + 热更新运行时变量，立即生效无需重启）"""
    try:
        data = await request.json()
        rerank_model = data.get("RERANK_MODEL", shared.RERANK_MODEL)
        if not isinstance(rerank_model, str):
            return {"error": "重排模型须为文字"}
        memory_rerank_on = shared._parse_bool(
            data.get("MEMORY_RERANK_ENABLED", shared.MEMORY_RERANK_ENABLED)
        )
        conversation_rerank_on = shared._parse_bool(
            data.get(
                "CONVERSATION_RERANK_ENABLED",
                shared.CONVERSATION_RERANK_ENABLED,
            )
        )
        if (memory_rerank_on or conversation_rerank_on) and not rerank_model.strip():
            return {"error": "启用重排需填写模型"}
        rerank_base_url = data.get("RERANK_BASE_URL", shared.RERANK_BASE_URL)
        rerank_api_key = data.get("RERANK_API_KEY", shared.RERANK_API_KEY)
        if not isinstance(rerank_base_url, str) or not isinstance(rerank_api_key, str):
            return {"error": "重排专用地址和钥匙须为文字"}
        rerank_base_url = rerank_base_url.strip()
        rerank_key_is_masked = _is_masked(rerank_api_key)
        rerank_api_key = (
            shared.RERANK_API_KEY
            if rerank_key_is_masked
            else rerank_api_key.strip()
        )
        import recall_rerank as _recall_rerank
        rerank_is_vertex = bool(rerank_base_url) and _recall_rerank.is_vertex_rerank_url(rerank_base_url)
        if not rerank_is_vertex and bool(rerank_base_url) != bool(rerank_api_key):
            return {"error": "重排专用地址和钥匙须同时填写或同时留空（Vertex AI 地址可留空钥匙）"}
        if (
            not rerank_is_vertex
            and rerank_key_is_masked
            and rerank_base_url != shared.RERANK_BASE_URL.strip()
        ):
            return {"error": "修改重排专用地址时须重新填写重排 API Key"}
        if memory_rerank_on or conversation_rerank_on:
            api_base_url = data.get("API_BASE_URL", shared.API_BASE_URL)
            if not isinstance(api_base_url, str):
                return {"error": "API Base URL 须为文字"}
            emb_base_url = data.get("EMBEDDING_BASE_URL", shared.EMBEDDING_BASE_URL)
            if not isinstance(emb_base_url, str):
                emb_base_url = shared.EMBEDDING_BASE_URL
            effective_base_url = (
                rerank_base_url
                or emb_base_url.strip()
                or api_base_url.strip()
            )
            parsed_rerank = urlsplit(effective_base_url)
            if parsed_rerank.scheme not in ("http", "https") or not parsed_rerank.hostname:
                return {"error": "请填写有效的重排、向量或基础 API Base URL"}
        updated = []
        skipped = []
        if data.pop("redetect_embedding", False) is True:
            await db_search.clear_embedding_detection()
            return {"status": "ok", "message": "已清除检测结果，下次向量请求会重新检测"}
        confirmed = data.pop("confirm_embedding_rebuild", False) is True
        retain_vectors = data.pop("retain_embedding_vectors", False) is True
        embedding_fields_present = retain_vectors or any(
            key in data for key in ("EMBEDDING_DIM", "EMBEDDING_BASE_URL", "EMBEDDING_MODEL")
        )
        embedding_dim = data.pop("EMBEDDING_DIM", shared.EMBEDDING_DIM)
        embedding_base_url = str(data.pop("EMBEDDING_BASE_URL", shared.EMBEDDING_BASE_URL))
        embedding_model = str(data.pop("EMBEDDING_MODEL", shared.EMBEDDING_MODEL))
        embedding_result = None
        if embedding_fields_present:
            embedding_key = str(data.get("EMBEDDING_API_KEY", shared.EMBEDDING_API_KEY)).strip()
            if _is_masked(embedding_key):
                embedding_key = shared.EMBEDDING_API_KEY
            try:
                embedding_dim = int(embedding_dim)
            except (TypeError, ValueError):
                return {"error": "Embedding 维度必须为正整数"}
            try:
                async with db_search.embedding_write_lock:
                    embedding_result = await db_core.save_embedding_settings(
                        embedding_base_url, embedding_model, embedding_dim, confirmed,
                        allow_empty=not bool(embedding_key),
                        retain_vectors=retain_vectors,
                    )
                    shared.EMBEDDING_BASE_URL = embedding_base_url
                    shared.EMBEDDING_MODEL = embedding_model
                    shared.EMBEDDING_DIM = embedding_dim
                    await db_search.sync_embedding_settings(embedding_result)
            except ValueError as e:
                return {"error": str(e)}
            except Exception:
                logger.exception("Embedding settings update failed")
                return {"error": "向量设置更新未完成，请刷新页面检查状态"}
            for key, value in (
                ("EMBEDDING_BASE_URL", embedding_base_url),
                ("EMBEDDING_MODEL", embedding_model),
                ("EMBEDDING_DIM", embedding_dim),
            ):
                os.environ[key] = str(value)
                updated.append(key)

        # 只存 os.environ 的变量
        _ENV_ONLY = {"MEMORY_MODEL": str}

        for key, value in data.items():
            # --- 打码字段特殊处理 ---
            if key in _MASKED_KEYS:
                str_val = str(value).strip()
                if _is_masked(str_val):
                    skipped.append(key)
                    continue
                if not str_val:
                    await db_core.set_gateway_config(key, "")
                    if key in shared.SETTINGS_TYPES:
                        setattr(shared, key, "")
                    os.environ[key] = ""
                    updated.append(key)
                    continue
                value = str_val

            # --- systemPrompt 特殊处理 ---
            if key == "systemPrompt":
                await db_core.set_gateway_config("systemPrompt", str(value))
                shared.invalidate_system_prompt_cache()
                updated.append("systemPrompt")
                print(f"[settings] systemPrompt 已更新（{len(str(value))} 字）")
                continue

            # --- 常规字段 ---
            await db_core.set_gateway_config(key, str(value))

            if key in shared.SETTINGS_TYPES:
                typed_value = shared.SETTINGS_TYPES[key](value)
                setattr(shared, key, typed_value)
                os.environ[key] = str(value)
                updated.append(key)
                if key in _MASKED_KEYS:
                    print(f"[settings] {key} 已更新")
                elif key == "MEMORY_PHRASES":
                    print(f"[settings] {key} 已更新 {len(typed_value)} 项")
                else:
                    print(f"[settings] {key} = {typed_value}")

            elif key in _ENV_ONLY:
                typed_value = _ENV_ONLY[key](value)
                os.environ[key] = str(typed_value)
                updated.append(key)
                print(f"[settings] {key} = {typed_value} (env)")

            else:
                skipped.append(key)

        if updated:
            shared.sync_memory_extractor_config()
        if embedding_result and embedding_result["applied"] and not embedding_result.get("retained"):
            db_search.kick_embedding_backfill()
            if shared.MEMORY_ENABLED and shared.MEMORY_VECTOR_ENABLED and shared.EMBEDDING_API_KEY:
                try:
                    await start_memory_embedding_backfill()
                except Exception:
                    logger.exception("Memory embedding backfill failed to start")
        if (
            "CONVERSATION_RECALL_ENABLED" in updated
            and shared.CONVERSATION_RECALL_ENABLED
        ):
            await db_search.rebuild_content_tsv()
            db_search.kick_embedding_backfill()

        return {
            "status": "ok",
            "updated": updated,
            "skipped": skipped,
            "vector_rebuilt": embedding_result["rebuilt"] if embedding_result else [],
            "vector_cleared": embedding_result["cleared"] if embedding_result else False,
            "vector_retained": embedding_result.get("retained", False) if embedding_result else False,
            "embedding_pending": embedding_result["pending"] if embedding_result else False,
            "message": f"已更新 {len(updated)} 项配置，立即生效"
        }
    except Exception:
        return shared._api_failure("保存设置失败")


@settings_router.get("/api/admin/recall-explain")
async def api_get_recall_explain(limit: int = 20):
    """返回最近有界环形队列里的召回诊断明细（最新在前，零数据库膨胀）。"""
    import memory_pipeline

    safe_limit = max(1, min(50, int(limit)))
    entries = memory_pipeline.get_recent_recall_explains(limit=safe_limit)
    return {
        "status": "ok",
        "count": len(entries),
        "entries": entries,
    }


@settings_router.post("/api/xhs/check-login")
async def check_xhs_cookie(request: Request):
    """检测当前或传入的小红书 Cookie 是否有效（绝不回传明文 Cookie）。"""
    try:
        try:
            body = await request.json()
        except Exception:
            body = {}
        raw_cookie = str((body or {}).get("cookie") or "").strip()
        if not raw_cookie or _is_masked(raw_cookie):
            cookie = (shared.XHS_COOKIE or os.getenv("XHS_COOKIE", "")).strip()
        else:
            cookie = raw_cookie
        res = await xhs_client.check_xhs_login(cookie)
        return {
            "status": "ok",
            "logged_in": bool(res.get("logged_in")),
            "nickname": res.get("nickname") or "",
            "user_id": res.get("user_id") or "",
            "red_id": res.get("red_id") or "",
            "error_code": res.get("error_code") or "",
        }
    except Exception:
        return shared._api_failure("检测小红书 Cookie 失败")
