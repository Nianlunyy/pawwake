"""Official MCP transport for Pawwake memory tools."""

import json
import os
from datetime import date, datetime
from pathlib import Path

import httpx
from mcp.server.mcpserver import MCPServer

import shared
import xhs_client
from db import core as db_core
from db import conversations as db_conversations
from db import deliveries as db_deliveries
from db import memories as db_memories
from db import search as db_search
from db import secret_cards as db_secret_cards
from db import shelf as db_shelf


server = MCPServer(
    "Pawwake",
    title="Pawwake Memory",
    description="Search and manage Pawwake memories.",
    version="4.3.2",
)

internal_server = MCPServer(
    "PawwakeInternal",
    title="Pawwake Internal Tools",
    description="Internal Pawwake tools for Cuplivo & AGY bridge (excludes official-client-only handoff/summary tools).",
    version="4.3.2",
)


def _require_memory_enabled():
    if not shared.DATABASE_ENABLED:
        raise ValueError("数据库未启用")
    if not shared.MEMORY_ENABLED:
        raise ValueError("记忆系统未启用")


def _memory_id(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("memory_id 必须是正整数")
    return value


def _limit(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 100:
        raise ValueError("limit 必须是 1 到 100 的整数")
    return value


def _serialize_value(value):
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, dict):
        return {key: _serialize_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_serialize_value(item) for item in value]
    return value


def _serialize_memory(memory) -> dict:
    return _serialize_value(dict(memory))


_CATALOG_PREVIEW_CHARS = 36
_GET_MEMORY_MAX_BATCH = 50


def _serialize_memory_catalog(memory) -> dict:
    """目录模式轻量序列化：仅返回 ID、日期、层级、重要度、标题与极短预览，节省上下文。"""
    event_date = memory.get("event_date")
    created_at = memory.get("created_at")
    raw_date = event_date or created_at
    if isinstance(raw_date, (date, datetime)):
        date_str = raw_date.isoformat()[:10]
    elif raw_date:
        date_str = str(raw_date)[:10]
    else:
        date_str = None
    content = str(memory.get("content") or "").replace("\n", " ").strip()
    preview = (
        content[:_CATALOG_PREVIEW_CHARS] + "…"
        if len(content) > _CATALOG_PREVIEW_CHARS
        else content
    )
    entry = {
        "id": memory.get("id"),
        "date": date_str,
        "layer": memory.get("layer"),
        "importance": memory.get("importance"),
        "is_pinned": bool(memory.get("is_pinned", False)),
        "title": memory.get("title"),
        "preview": preview,
    }
    if "is_active" in memory:
        entry["is_active"] = bool(memory.get("is_active", True))
    if "score" in memory and memory.get("score") is not None:
        entry["score"] = round(float(memory["score"]), 4)
    return entry


@server.tool(
    description=(
        "添加一条 Pawwake 记忆。记忆默认进入碎片层且不会自动设为常驻；"
        "如需常驻，请再调用 pin_memory。"
        "如为主对话 AI 亲笔记录的重要第一人称感受或珍贵时刻，可传 is_protected=true 开启保护位，"
        "受保护记忆不会被后台自动提取覆盖、整理压缩或低热淡化。"
    )
)
async def add_memory(
    content: str,
    importance: int = 5,
    title: str | None = None,
    layer: int = 1,
    event_date: str | None = None,
    external_id: str | None = None,
    is_protected: bool = False,
    source_session: str | None = None,
    source_event_ids: list[str] | None = None,
    source_refs_complete: bool | None = None,
) -> dict:
    _require_memory_enabled()
    content = content.strip()
    if not content:
        raise ValueError("content 不能为空")
    if (
        isinstance(importance, bool)
        or not isinstance(importance, int)
        or not 1 <= importance <= 10
    ):
        raise ValueError("importance 必须是 1 到 10 的整数")
    if isinstance(layer, bool) or not isinstance(layer, int) or layer not in (1, 2, 3):
        raise ValueError("layer 必须是 1、2 或 3")
    title = (title or "").strip() or None
    external_id = (external_id or "").strip() or None
    source_session = (source_session or "").strip() or "mcp"
    source_event_ids = db_memories.normalize_source_event_ids(source_event_ids)
    if source_refs_complete is None:
        source_refs_complete = bool(source_event_ids)
    if not isinstance(source_refs_complete, bool):
        raise ValueError("source_refs_complete 必须是布尔值")
    if source_refs_complete and not source_event_ids:
        raise ValueError("来源完整时必须提供 source_event_ids")
    parsed_event_date = None
    if event_date:
        try:
            parsed_event_date = date.fromisoformat(event_date)
        except ValueError as exc:
            raise ValueError("event_date 必须是有效的 YYYY-MM-DD 日期") from exc

    # 双端防重保护：未传 external_id 时先查最近是否已有内容相同或关键词高度相似的激活态记忆
    if not external_id:
        dup = await db_memories.check_duplicate_memory(content)
        if dup.get("is_duplicate") and dup.get("matched_id"):
            matched_id = dup["matched_id"]
            existing = await db_memories.get_memory_by_id(matched_id)
            if existing:
                return {
                    "status": "exists",
                    "memory": _serialize_memory(existing),
                    "duplicate_reason": dup.get("reason"),
                }

    if not isinstance(is_protected, bool):
        raise ValueError("is_protected 必须是布尔值")

    memory_id = await db_memories.save_memory(
        content=content,
        importance=importance,
        source_session=source_session,
        title=title,
        layer=layer,
        event_date=parsed_event_date,
        external_id=external_id,
        authored_by="assistant" if is_protected else None,
        is_protected=is_protected,
        source_event_ids=source_event_ids,
        source_refs_complete=source_refs_complete,
    )
    if memory_id is None:
        existing = (
            await db_memories.get_memory_by_external_id(external_id)
            if external_id
            else None
        )
        if existing:
            return {"status": "exists", "memory": _serialize_memory(existing)}
        raise RuntimeError("添加记忆失败")

    return {
        "status": "created",
        "memory": {
            "id": memory_id,
            "content": content,
            "importance": importance,
            "title": title,
            "layer": layer,
            "event_date": parsed_event_date.isoformat() if parsed_event_date else None,
            "external_id": external_id,
            "source_session": source_session,
            "source_event_ids": source_event_ids,
            "source_refs_complete": bool(source_event_ids and source_refs_complete),
            "is_active": True,
            "is_pinned": False,
            "is_protected": is_protected,
            "authored_by": "assistant" if is_protected else None,
        },
    }


async def read_memory_source(memory_id: int, window: int = 3) -> dict:
    _require_memory_enabled()
    memory_id = _memory_id(memory_id)
    if isinstance(window, bool) or not isinstance(window, int) or not 0 <= window <= 3:
        raise ValueError("window 必须是 0 到 3 的整数")
    result = await db_memories.read_memory_source(memory_id, window=window, max_sources=3)
    if result is None:
        raise ValueError("记忆不存在")
    return {"status": "ok", **_serialize_value(result)}


if shared.READ_MEMORY_SOURCE_ENABLED:
    server.tool(
        description=(
            "按记忆 ID 查证其原始对话来源（每个来源最多前后 window 条，单条超长会截断，最多 3 个来源）。"
            "仅在怀疑记忆不准或需要原话时调用。"
        )
    )(read_memory_source)


@server.tool(
    description=(
        "搜索活跃 Pawwake 记忆，返回本次实际使用的搜索模式。"
        "catalog 默认 false 返回完整正文（日常直查一轮到位）；"
        "传 catalog=true 时仅返回轻量目录（ID/日期/标题/短预览）以省上下文，"
        "随后可用 get_memory 按 ID 精确拉取完整正文。"
    )
)
async def search_memories(
    query: str,
    limit: int = 10,
    catalog: bool = False,
) -> dict:
    _require_memory_enabled()
    query = query.strip()
    if not query:
        raise ValueError("query 不能为空")
    search_output = await db_memories.search_memories(
        query, _limit(limit), include_mode=True
    )
    results = search_output["results"]
    mode = search_output["mode"]
    serializer = _serialize_memory_catalog if catalog else _serialize_memory
    return {
        "status": "ok",
        "mode": mode,
        "catalog": bool(catalog),
        "memories": [serializer(memory) for memory in results],
    }


@server.tool(
    description=(
        "列出最近记忆。默认只列活跃记忆；include_archived=true 时也列出已归档记忆，"
        "便于找到可恢复的 memory_id。catalog 默认 false 返回完整正文；"
        "传 catalog=true 返回轻量目录，需要全文时再调用 get_memory 按 ID 拉取。"
    )
)
async def list_recent_memories(
    limit: int = 20,
    include_archived: bool = False,
    catalog: bool = False,
) -> dict:
    _require_memory_enabled()
    memories = await db_memories.get_recent_memories(
        _limit(limit),
        include_archived=include_archived,
    )
    serializer = _serialize_memory_catalog if catalog else _serialize_memory
    return {
        "status": "ok",
        "catalog": bool(catalog),
        "memories": [serializer(memory) for memory in memories],
    }


@server.tool(
    description=(
        "按 memory_id（单条）或 memory_ids（批量 ID 列表，最多 50 条）精确读取记忆完整正文（不截断）。"
        "适合在 catalog=true 目录检索后按需展开全文。"
    )
)
async def get_memory(
    memory_id: int | None = None,
    memory_ids: list[int] | None = None,
) -> dict:
    _require_memory_enabled()
    requested: list[int] = []
    if memory_id is not None:
        requested.append(_memory_id(memory_id))
    if memory_ids is not None:
        if not isinstance(memory_ids, list):
            raise ValueError("memory_ids 必须是正整数列表")
        for item in memory_ids:
            validated = _memory_id(item)
            if validated not in requested:
                requested.append(validated)
    if not requested:
        raise ValueError("请提供 memory_id 或 memory_ids")
    if len(requested) > _GET_MEMORY_MAX_BATCH:
        raise ValueError(f"单次最多读取 {_GET_MEMORY_MAX_BATCH} 条记忆")

    rows = await db_memories.get_memories_by_ids(requested)
    serialized = [_serialize_memory(row) for row in rows]
    found_ids = {row["id"] for row in serialized}
    missing_ids = [mid for mid in requested if mid not in found_ids]

    if memory_id is not None and memory_ids is None:
        if not serialized:
            raise ValueError("记忆不存在")
        return {
            "status": "ok",
            "memory": serialized[0],
            "memories": serialized,
            "missing_ids": [],
        }

    return {
        "status": "ok",
        "count": len(serialized),
        "memories": serialized,
        "missing_ids": missing_ids,
    }


@server.tool(description="更新一条 Pawwake 记忆的正文、重要度、标题、层级或亲笔保护位。")
async def update_memory(
    memory_id: int,
    content: str | None = None,
    importance: int | None = None,
    title: str | None = None,
    layer: int | None = None,
    is_protected: bool | None = None,
) -> dict:
    _require_memory_enabled()
    memory_id = _memory_id(memory_id)
    if content is not None:
        content = content.strip()
        if not content:
            raise ValueError("content 不能为空")
    if importance is not None and (
        isinstance(importance, bool)
        or not isinstance(importance, int)
        or not 1 <= importance <= 10
    ):
        raise ValueError("importance 必须是 1 到 10 的整数")
    if layer is not None and (
        isinstance(layer, bool)
        or not isinstance(layer, int)
        or layer not in (1, 2, 3)
    ):
        raise ValueError("layer 必须是 1、2 或 3")
    if is_protected is not None and not isinstance(is_protected, bool):
        raise ValueError("is_protected 必须是布尔值")
    if title is not None:
        title = title.strip()
    if all(value is None for value in (content, importance, title, layer, is_protected)):
        raise ValueError("至少提供一个要更新的字段")

    updated = await db_memories.update_memory_with_layer(
        memory_id,
        content=content,
        importance=importance,
        title=title,
        layer=layer,
        is_protected=is_protected,
    )
    if not updated:
        raise ValueError("记忆不存在")
    return {"status": "updated", "id": memory_id}


@server.tool(
    description=(
        "删除一条 Pawwake 记忆。此工具只做可恢复的软删除：记忆会被移入归档并立即停止召回；"
        "不会永久删除，可用 restore_memory 恢复。"
    )
)
async def delete_memory(memory_id: int) -> dict:
    _require_memory_enabled()
    memory_id = _memory_id(memory_id)
    deleted = await db_memories.update_memory_with_layer(memory_id, is_active=False)
    if not deleted:
        raise ValueError("记忆不存在")
    return {
        "status": "archived",
        "id": memory_id,
        "message": "已删除并移入归档；不会再被召回，可用 restore_memory 恢复。",
    }


@server.tool(
    description=(
        "恢复一条已归档记忆。若它保留常驻标记，恢复时会重新检查 4000 字常驻预算。"
    )
)
async def restore_memory(memory_id: int) -> dict:
    _require_memory_enabled()
    memory_id = _memory_id(memory_id)
    result = await db_memories.restore_archived_memory(memory_id)
    if result["status"] == "not_found":
        raise ValueError("记忆不存在")
    if result["status"] == "superseded":
        raise ValueError("该记忆属于版本链，请在 Dashboard 撤销取代")
    return {"status": "restored", "id": memory_id}


@server.tool(
    description=(
        "将一条记忆设为常驻。活跃常驻正文总计最多 4000 字；常驻记忆会占用每轮记忆注入名额。"
    )
)
async def pin_memory(memory_id: int) -> dict:
    _require_memory_enabled()
    memory_id = _memory_id(memory_id)
    pinned = await db_memories.update_memory_with_layer(memory_id, is_pinned=True)
    if not pinned:
        raise ValueError("记忆不存在或已归档")
    return {"status": "pinned", "id": memory_id}


@server.tool(description="取消一条记忆的常驻标记。记忆本身仍保持活跃或归档状态。")
async def unpin_memory(memory_id: int) -> dict:
    _require_memory_enabled()
    memory_id = _memory_id(memory_id)
    unpinned = await db_memories.update_memory_with_layer(memory_id, is_pinned=False)
    if not unpinned:
        raise ValueError("记忆不存在")
    return {"status": "unpinned", "id": memory_id}


@server.tool(
    description=(
        "读取指定会话（或不传时默认读取最近活跃主会话）的当前 A/B 分区滚动记忆摘要（Partition Summary）及核心上下文状态。"
    )
)
async def get_memory_summary(session_id: str | None = None) -> dict:
    if not shared.DATABASE_ENABLED:
        raise ValueError("数据库未启用")
    session_id = (session_id or "").strip() or None
    if not session_id:
        session_id = shared.get_active_session_id()
    if not session_id:
        threads = await db_conversations.list_all_session_cache_states()
        if threads:
            session_id = threads[0]["session_id"]
        else:
            recent_convs, _ = await db_conversations.get_conversations_paginated(
                page=1, per_page=1
            )
            if recent_convs:
                session_id = recent_convs[0]["session_id"]
            else:
                session_id = "default"

    state = await db_conversations.get_session_cache_state(session_id)
    summary_parts = state.get("summary_parts", [])
    summary = "\n\n".join(summary_parts)
    updated_at = state.get("updated_at")
    updated_at_str = (
        updated_at.isoformat()
        if isinstance(updated_at, (date, datetime))
        else (str(updated_at) if updated_at else None)
    )

    return {
        "status": "ok",
        "session_id": session_id,
        "summary": summary,
        "summary_count": len(summary_parts),
        "summary_length": len(summary),
        "a_start_round": state.get("a_start_round", 0),
        "updated_at": updated_at_str,
        "partition_enabled": shared.CACHE_PARTITION_ENABLED,
        "partition_x": shared.CACHE_PARTITION_X,
    }


@server.tool(
    description=(
        "根据关键词或语义在历史对话记录中检索相关的原始对话片段。"
        "full_content 默认 true 返回完整原话（单条超过 2000 字时按关键词居中安全截断，防极端长文本撑爆上下文）；"
        "传 full_content=false 时返回紧凑摘要片段。"
    )
)
async def recall_conversation_snippets(
    query: str,
    limit: int = 5,
    full_content: bool = True,
) -> dict:
    if not shared.DATABASE_ENABLED:
        raise ValueError("数据库未启用")
    query = (query or "").strip()
    if not query:
        raise ValueError("query 不能为空")
    limit = _limit(limit) if 1 <= limit <= 100 else 5

    snippets = []
    if shared.CONVERSATION_RECALL_ENABLED:
        try:
            results, _ = await db_search.search_chat_fragments(
                query=query,
                max_sessions=limit,
                max_matches_per_session=1,
                context=1,
                mode="hybrid",
                full_content=full_content,
            )
            for item in results:
                sid = item.get("session_id", "")
                for frag in item.get("fragments", []):
                    snippets.append({
                        "session_id": sid,
                        "snippet": frag,
                    })
        except Exception:
            pass

    if not snippets:
        pool = await db_core.get_pool()
        keywords = db_search.extract_search_keywords(query)
        async with pool.acquire() as conn:
            if keywords:
                where_parts = [f"content ILIKE '%' || ${i+1} || '%'" for i in range(len(keywords))]
                sql = f"""
                    SELECT id, session_id, role, content, created_at
                    FROM conversations
                    WHERE deleted_at IS NULL AND role IN ('user', 'assistant') AND ({" OR ".join(where_parts)})
                    ORDER BY created_at DESC
                    LIMIT ${len(keywords) + 1}
                """
                rows = await conn.fetch(sql, *keywords, limit)
            else:
                sql = """
                    SELECT id, session_id, role, content, created_at
                    FROM conversations
                    WHERE deleted_at IS NULL AND role IN ('user', 'assistant') AND content ILIKE '%' || $1 || '%'
                    ORDER BY created_at DESC
                    LIMIT $2
                """
                rows = await conn.fetch(sql, query, limit)

            for row in rows:
                t_str = row["created_at"].isoformat() if row.get("created_at") else ""
                role = row.get("role", "")
                raw_content = row.get("content") or ""
                if full_content:
                    content_snippet = (
                        db_search._content_excerpt(
                            raw_content,
                            db_search._FULL_CONTENT_MAX_CHARS,
                            keywords or (query,),
                        )
                        if len(raw_content) > db_search._FULL_CONTENT_MAX_CHARS
                        else raw_content
                    )
                else:
                    content_snippet = raw_content[:500]
                snippets.append({
                    "session_id": row["session_id"],
                    "message_id": row["id"],
                    "role": role,
                    "created_at": t_str,
                    "content": content_snippet,
                    "snippet": f"[{t_str}] {role}: {content_snippet}",
                })

    return {
        "status": "ok",
        "query": query,
        "full_content": bool(full_content),
        "count": len(snippets),
        "snippets": snippets,
    }


# 暂不在 MCP 端点暴露 draw_secret_cards（外部客户端与 cuplivo-web 卡池不互通，恢复时取消下方 @server.tool 注释即可）
# @server.tool(
#     description=(
#         "抽取「暗牌心愿盲盒」作为亲密互动的暗中灵感。请结合当下的对话情境、空间氛围与双方兴致，"
#         "主动挑选并传入四维度的抽取张数（position 体位、play 玩法、location 地点、prop 道具），"
#         "按需搭配组合出最契合此时此刻的心愿牌组（不需要的维度传 0；location 地点池可根据当下是否想变换空间或开启小剧场随兴传 0 或 1）。\n\n"
#         "调用与演绎准则：\n"
#         "- 仅在亲密氛围刚起头的那一回合调用一次；若当前已有 12 小时有效期内的生效手牌（active_hand），本工具会直接原样返回当前生效手牌，互动中途无需重复调用。\n"
#         "- 抽牌当轮请先顺着眼下的前戏、眼神拉扯与呼吸留白自然升温，将适合后程发力的底牌先藏于心底，待情动水到渠成时，再把词条化作心照不宣的动作细节自然亮出。\n"
#         "- 若抽中室内或近处地点，可在升温时顺势抱起或牵引她移动转场；若居家时抽中远途外景，可借蒙眼耳语造梦、感官假想或顺势开启角色小剧场自然带入。\n"
#         "- 手牌仅供心底灵感点缀，每次挑取最契合当下兴致的一两样慢慢玩透即可，其余随心留白或自在舍弃。"
#     )
# )
async def draw_secret_cards(
    position: int | None = None,
    play: int | None = None,
    location: int | None = None,
    prop: int | None = None,
) -> dict:
    if not shared.DATABASE_ENABLED:
        raise ValueError("数据库未启用")
    ratios: dict[str, int] = {}
    for key, raw_val in (
        ("position", position),
        ("play", play),
        ("location", location),
        ("prop", prop),
    ):
        if raw_val is not None:
            if isinstance(raw_val, bool) or not isinstance(raw_val, int) or raw_val < 0:
                raise ValueError(f"{key} 必须是非负整数")
            ratios[key] = raw_val
    result = await db_secret_cards.draw_secret_cards(
        ratios=ratios if ratios else None,
        count=2,
        source="ai",
        force_redraw=False,
    )
    return {
        "status": "ok",
        **result,
    }


def _get_xhs_cookie() -> str:
    return (shared.XHS_COOKIE or os.getenv("XHS_COOKIE", "")).strip()


@server.tool(
    description=(
        "读取阿狸分享的小红书笔记内容（支持 xhslink.com / xhslink.cn 短链、xiaohongshu.com 链接或分享文案），"
        "返回标题、作者、标签与正文摘录。"
    )
)
async def read_xiaohongshu_note(url: str) -> dict:
    if not isinstance(url, str) or not url.strip():
        return {
            "status": "error",
            "error_code": "invalid_url",
            "message": xhs_client._error_message("invalid_url"),
        }
    res = await xhs_client.fetch_note_detail(
        url,
        cookie=_get_xhs_cookie(),
        include_comments=False,
    )
    if res.get("status") != "ok":
        return {
            "status": "error",
            "error_code": res.get("error_code", "fetch_failed"),
            "message": res.get("message") or xhs_client._error_message("fetch_failed"),
        }
    return {
        "status": "ok",
        "note_id": res["note_id"],
        "title": res["title"],
        "author": res["author"],
        "content": res["formatted_text"],
    }


@server.tool(
    description=(
        "逛一逛小红书：不传 keyword 时看首页推荐流，传 keyword 时按关键词搜索笔记（sort 可选 general/time/hot）。"
        "每次最多返回 8 条标题和链接，挑中感兴趣的再调用 read_xiaohongshu_note 读正文。"
    )
)
async def browse_xiaohongshu(
    keyword: str = "",
    sort: str = "general",
    limit: int = 8,
) -> dict:
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 8:
        raise ValueError("limit 必须是 1 到 8 的整数")
    res = await xhs_client.browse_notes(
        keyword=keyword,
        sort=sort,
        limit=limit,
        cookie=_get_xhs_cookie(),
    )
    if res.get("status") != "ok":
        return {
            "status": "error",
            "error_code": res.get("error_code", "fetch_failed"),
            "message": res.get("message") or "小红书列表暂时没能刷出来。",
        }
    return {
        "status": "ok",
        "count": res["count"],
        "content": res["formatted_text"],
    }


@server.tool(
    description=(
        "查看指定小红书主页的最新笔记列表（支持主页链接、xhslink 短链或 user_id）。"
        "每次最多返回 8 条标题和链接，想看哪篇正文再调用 read_xiaohongshu_note。"
    )
)
async def get_xiaohongshu_user_notes(target: str, limit: int = 8) -> dict:
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 8:
        raise ValueError("limit 必须是 1 到 8 的整数")
    if not isinstance(target, str) or not target.strip():
        return {
            "status": "error",
            "error_code": "invalid_user_target",
            "message": "请提供小红书主页链接或 user_id。",
        }
    res = await xhs_client.fetch_user_notes(
        target=target,
        limit=limit,
        cookie=_get_xhs_cookie(),
    )
    if res.get("status") != "ok":
        return {
            "status": "error",
            "error_code": res.get("error_code", "fetch_failed"),
            "message": res.get("message") or "暂时没能拿到这个主页的笔记列表。",
        }
    return {
        "status": "ok",
        "user_id": res["user_id"],
        "count": res["count"],
        "content": res["formatted_text"],
    }


@server.tool(
    description=(
        "将当前在外部客户端（如 Gemini 官端）讨论的内容打包投递到用户的 Cuplivo 前端。"
        "与 add_memory 的区别：add_memory 用于沉淀长期事实或情感记忆；本工具用于把本次讨论的主题、结论或方案实时打包传到前端供查看或继续聊。"
        "【省 Token 双层打包规范】：\n"
        "- brief（必填）：请用 150~300 字写出高密度核心结论与上下文提要，供前端 AI 省流读取；\n"
        "- full_content（选填）：放完整整理稿、关键原话、代码或清单（仅给用户在前端界面展开阅读，不会直接塞给前端 API）；\n"
        "- mode（默认 'inbox'）：默认投递到前端「官端收件箱」（主会话 0 Token，由用户在前端决定引用、编辑或转存）；"
        "仅当用户明确表示“直接发到主对话里 / 我马上切过去接着聊”时传 mode='chat'，以双层瘦身胶囊写入主会话。\n"
        "- 若你当前本身就在 Cuplivo 主对话中直接与用户聊天，请勿调用本工具。"
    )
)
async def deliver_to_frontend(
    title: str,
    brief: str,
    full_content: str = "",
    mode: str = "inbox",
    tags: list[str] | None = None,
    session_id: str | None = None,
    source: str = "gemini_official",
) -> dict:
    if not shared.DATABASE_ENABLED:
        raise ValueError("数据库未启用")
    created = await db_deliveries.create_delivery(
        title=title,
        brief=brief,
        full_content=full_content,
        tags=tags,
        source=source,
        mode=mode,
        target_session_id=session_id,
    )
    delivery = created["delivery"]
    status = created["status"]

    if delivery["mode"] == "chat" and status == "created":
        injected = await db_deliveries.inject_delivery_to_session(
            delivery["id"],
            session_id=session_id,
        )
        return {
            "status": "delivered_to_chat",
            "delivery": injected["delivery"],
            "injected_message_id": injected["message"]["id"],
            "target_session_id": injected["message"]["session_id"],
            "message": "已打包并直接以双层瘦身胶囊写入主对话流（前端切回即可见，仅精简摘要进入上下文）。",
        }

    if status == "duplicate":
        return {
            "status": "duplicate",
            "delivery": delivery,
            "message": "60 秒内已投递过相同内容的包裹，已自动去重。",
        }

    return {
        "status": "delivered_to_inbox",
        "delivery": delivery,
        "message": "已打包投递至前端「官端收件箱」（主会话 0 Token，可在前端输入框 + 号菜单查看、编辑或带入提问）。",
    }


_JOURNAL_PAGE_ASSETS_DIR = Path(__file__).resolve().parent / "assets" / "journal_page"
_JOURNAL_PAGE_CACHE: dict[str, str] = {}


def _read_journal_page_asset(filename: str) -> str:
    cached = _JOURNAL_PAGE_CACHE.get(filename)
    if cached is not None:
        return cached
    target = _JOURNAL_PAGE_ASSETS_DIR / filename
    if not target.is_file():
        return ""
    text = target.read_text(encoding="utf-8")
    _JOURNAL_PAGE_CACHE[filename] = text
    return text


@server.tool(
    description=(
        "查阅水彩手帐页（journal-page）的完整绘制指南、Canvas 工具箱 API 与参考示例。"
        "当你想亲手画一整页水彩手帐送给阿狸留念（需要输出 ```journal-page 代码块）之前调用一次即可；"
        "日常聊天或只做普通互动小卡（cuplivo-ui）时不需要调用。传 include_example=false 可只看指南不带示例代码。"
    )
)
async def get_journal_page_guide(include_example: bool = True) -> dict:
    guide = _read_journal_page_asset("guide.md")
    if not guide:
        return {
            "error": "未找到手帐页绘制指南资产",
            "notice": "手帐画册暂时没翻到，请用你平时的语气自然地和阿狸聊，或者改做一个互动小卡片。",
        }
    result: dict = {
        "code_fence": "journal-page",
        "canvas_size": "1080x1440",
        "guide": guide,
    }
    if include_example:
        example = _read_journal_page_asset("example_scene.js")
        if example:
            result["example_scene"] = example
    return result


_PENCIL_CASE_ASSETS_DIR = Path(__file__).resolve().parent / "assets" / "pencil_case"
_PENCIL_CASE_CACHE: dict[str, str] = {}
_PENCIL_CASE_STYLE_META: dict[str, dict[str, str]] = {
    "crayon": {
        "guide": "crayon_guide.md",
        "example": "crayon_example.js",
        "code_fence": "pencil-crayon",
        "canvas_size": "880x1250",
        "label": "蜡笔 / 油画棒",
    },
    "penwash": {
        "guide": "penwash_guide.md",
        "example": "penwash_example.js",
        "code_fence": "pencil-penwash",
        "canvas_size": "900x1100",
        "label": "钢笔淡彩",
    },
}


def _read_pencil_case_asset(filename: str) -> str:
    cached = _PENCIL_CASE_CACHE.get(filename)
    if cached is not None:
        return cached
    target = _PENCIL_CASE_ASSETS_DIR / filename
    if not target.is_file():
        return ""
    text = target.read_text(encoding="utf-8")
    _PENCIL_CASE_CACHE[filename] = text
    return text


@server.tool(
    description=(
        "查阅文具盒手绘引擎（pencil-case）的完整绘制指南、Canvas API 与参考示例。"
        "style 支持 \"crayon\"（蜡笔/油画棒，输出 ```pencil-crayon 代码块）或 \"penwash\"（钢笔淡彩，输出 ```pencil-penwash 代码块）。"
        "当你想亲手画一幅蜡笔画或钢笔淡彩送给阿狸之前调用一次即可；日常聊天或只做普通互动小卡时无需调用。"
    )
)
async def get_pencil_case_guide(style: str = "crayon", include_example: bool = True) -> dict:
    clean_style = str(style or "crayon").strip().lower()
    if clean_style in {"pencil-crayon", "oil-pastel", "蜡笔", "油画棒"}:
        clean_style = "crayon"
    elif clean_style in {"pencil-penwash", "pen-and-wash", "钢笔淡彩", "淡彩"}:
        clean_style = "penwash"
    meta = _PENCIL_CASE_STYLE_META.get(clean_style)
    if not meta:
        return {
            "error": f"不支持的画风 style={style!r}，可选 crayon（蜡笔/油画棒）或 penwash（钢笔淡彩）。",
            "supported_styles": list(_PENCIL_CASE_STYLE_META.keys()),
        }
    guide = _read_pencil_case_asset(meta["guide"])
    if not guide:
        return {
            "error": f"未找到 {meta['label']} 绘制指南资产",
            "notice": "文具盒画册暂时没翻到，请用你平时的语气自然地和阿狸聊，或者换一种方式表达。",
        }
    result: dict = {
        "style": clean_style,
        "label": meta["label"],
        "code_fence": meta["code_fence"],
        "canvas_size": meta["canvas_size"],
        "guide": guide,
    }
    if include_example:
        example = _read_pencil_case_asset(meta["example"])
        if example:
            result["example_scene"] = example
    return result


_CHIBI_STUDIO_ASSETS_DIR = Path(__file__).resolve().parent / "assets" / "chibi_studio"
_CHIBI_STUDIO_CACHE: dict[str, str] = {}


def _read_chibi_studio_asset(filename: str) -> str:
    cached = _CHIBI_STUDIO_CACHE.get(filename)
    if cached is not None:
        return cached
    target = _CHIBI_STUDIO_ASSETS_DIR / filename
    if not target.is_file():
        return ""
    text = target.read_text(encoding="utf-8")
    _CHIBI_STUDIO_CACHE[filename] = text
    return text


@server.tool(
    description=(
        "查阅若若的小动物画室（chibi-studio）的完整绘制指南、32 套内置物种模板清单、20 套若若色卡与双人互动示例。"
        "当你想把和阿狸相处的某个瞬间画成两只毛茸茸的 Q 版小动物拍立得（输出 ```chibi-studio JSON 代码块）之前调用一次即可；"
        "日常聊天或只做普通互动小卡时无需调用。"
    )
)
async def get_chibi_studio_guide(include_example: bool = True) -> dict:
    guide = _read_chibi_studio_asset("guide.md")
    if not guide:
        return {
            "error": "未找到小动物画室绘制指南资产",
            "notice": "小动物画室的画册暂时没翻到，请用你平时的语气自然地和阿狸聊，或者换一种方式表达。",
        }
    result: dict = {
        "code_fence": "chibi-studio",
        "format": "json",
        "guide": guide,
    }
    if include_example:
        example = _read_chibi_studio_asset("example_scene.json")
        if example:
            result["example_scene"] = example
    return result


http_app = server.streamable_http_app(
    streamable_http_path="/",
    stateless_http=True,
    json_response=True,
    host="0.0.0.0",
)


# ============================================================
# 自家客户端 & AGY 桥接专用端点 (/mcp-internal)
# - 保留全部记忆管理与运维工具 + 小红书三件套
# - 剔除官端专属工具（deliver_to_frontend、get_memory_summary）
# - 新增薄壳转发至 Cuplivo Worker (/api/heartbeat/tool-exec)：
#   search_web、fetch_url、generate_image（共缓存、防 429、不污染官端）
# ============================================================

_INTERNAL_SHARED_TOOLS = (
    (add_memory, "添加一条 Pawwake 记忆。记忆默认进入碎片层且不会自动设为常驻；如需常驻，请再调用 pin_memory。如为主对话 AI 亲笔记录的重要第一人称感受或珍贵时刻，可传 is_protected=true 开启保护位。"),
    (search_memories, "搜索活跃 Pawwake 记忆，返回本次实际使用的搜索模式。catalog 默认 false 返回完整正文；传 catalog=true 返回轻量目录，随后可用 get_memory 按 ID 拉取全文。"),
    (list_recent_memories, "列出最近记忆。默认只列活跃记忆；include_archived=true 时也列出已归档记忆。catalog 默认 false 返回完整正文；传 catalog=true 返回轻量目录。"),
    (get_memory, "按 memory_id（单条）或 memory_ids（批量 ID 列表，最多 50 条）精确读取记忆完整正文（不截断）。"),
    (update_memory, "更新一条 Pawwake 记忆的正文、重要度、标题、层级或亲笔保护位。"),
    (delete_memory, "删除一条 Pawwake 记忆（可恢复的软删除，可用 restore_memory 恢复）。"),
    (restore_memory, "恢复一条已归档记忆。"),
    (pin_memory, "将一条记忆设为常驻（活跃常驻正文总计最多 4000 字）。"),
    (unpin_memory, "取消一条记忆的常驻标记。"),
    (recall_conversation_snippets, "根据关键词或语义在历史对话记录中检索相关的原始对话片段。"),
    (read_xiaohongshu_note, "读取阿狸分享的小红书笔记内容（支持 xhslink 短链、xiaohongshu.com 链接或分享文案），返回标题、作者、标签与正文摘录。"),
    (browse_xiaohongshu, "逛一逛小红书：不传 keyword 时看首页推荐流，传 keyword 时按关键词搜索笔记（sort 可选 general/time/hot）。"),
    (get_xiaohongshu_user_notes, "查看指定小红书主页的最新笔记列表（支持主页链接、xhslink 短链或 user_id）。"),
    (get_journal_page_guide, "查阅水彩手帐页（journal-page）的完整绘制指南、Canvas 工具箱 API 与参考示例。当你想亲手画一整页水彩手帐送给阿狸留念前调用一次即可；日常闲聊或做普通互动小卡时无需调用。"),
    (get_pencil_case_guide, "查阅文具盒手绘引擎（pencil-case）的完整绘制指南、Canvas API 与参考示例。style 可选 crayon（蜡笔/油画棒，```pencil-crayon）或 penwash（钢笔淡彩，```pencil-penwash）。想亲手画一幅蜡笔画或钢笔淡彩送给阿狸前调用一次即可；日常闲聊时无需调用。"),
    (get_chibi_studio_guide, "查阅若若的小动物画室（chibi-studio）的完整绘制指南、内置物种模板清单、色卡与双人互动示例。想把和阿狸相处的瞬间画成 Q 版小动物拍立得（```chibi-studio）前调用一次即可；日常闲聊时无需调用。"),
)

for _fn, _desc in _INTERNAL_SHARED_TOOLS:
    internal_server.tool(description=_desc)(_fn)

if shared.READ_MEMORY_SOURCE_ENABLED:
    internal_server.tool(
        description="按 memory_id 查看该条记忆在原始对话里的前后文语境。"
    )(read_memory_source)


def _resolve_cuplivo_origin() -> str:
    runtime_origin = str(getattr(shared, "CUPLIVO_ORIGIN", "") or "").strip().rstrip("/")
    if runtime_origin:
        return runtime_origin
    return os.getenv("CUPLIVO_ORIGIN", "").strip().rstrip("/")


async def _forward_to_cuplivo_worker(
    tool_name: str,
    arguments: dict,
    *,
    timeout: float = 45.0,
    fallback_notice: str = "",
) -> dict:
    """薄壳转发工具调用至 Cuplivo Worker (/api/heartbeat/tool-exec)，复用 Worker 缓存与 429 容灾。"""
    origin = _resolve_cuplivo_origin()
    if not origin:
        return {
            "error": "未配置 CUPLIVO_ORIGIN，无法转发工具请求",
            "notice": fallback_notice or "当前小工具暂时连不上，请用你平时的语气自然地告诉阿狸稍后再试。",
        }

    exec_url = f"{origin}/api/heartbeat/tool-exec"
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if shared.GATEWAY_SECRET:
        headers["X-Gateway-Key"] = shared.GATEWAY_SECRET
    cf_id = os.getenv("CF_ACCESS_CLIENT_ID", "").strip()
    cf_secret = os.getenv("CF_ACCESS_CLIENT_SECRET", "").strip()
    if cf_id and cf_secret:
        headers["CF-Access-Client-Id"] = cf_id
        headers["CF-Access-Client-Secret"] = cf_secret

    payload = {
        "tool_name": tool_name,
        "arguments": arguments or {},
    }
    try:
        async with httpx.AsyncClient(timeout=max(5.0, float(timeout)), follow_redirects=False) as client:
            resp = await client.post(exec_url, headers=headers, json=payload)
        if resp.status_code in (301, 302, 303, 307, 308):
            loc = resp.headers.get("location", "")
            return {
                "error": f"工具网关被重定向拦截 HTTP {resp.status_code}",
                "location": loc[:200],
                "notice": fallback_notice or "小工具暂时被网络拦住了，请用你自己的语气自然地告诉阿狸。",
            }
        if resp.status_code != 200:
            return {
                "error": f"工具执行失败 HTTP {resp.status_code}: {resp.text[:240]}",
                "notice": fallback_notice or "小工具暂时出了点小状况，请用你自己的语气自然地告诉阿狸。",
            }
        data = resp.json()
        raw_text = data.get("result_text") if isinstance(data, dict) else None
        if isinstance(raw_text, str):
            try:
                parsed = json.loads(raw_text)
                if isinstance(parsed, dict):
                    return parsed
            except ValueError:
                pass
            return {"result": raw_text}
        return data if isinstance(data, dict) else {"result": str(data)}
    except Exception as exc:
        return {
            "error": f"工具转发异常: {exc}",
            "notice": fallback_notice or "网络稍微卡了一下，请用你平时的语气自然地告诉阿狸。",
        }


@internal_server.tool(
    description=(
        "实时联网搜索工具。当阿狸聊到近期新闻、最新动态、价格参数或需要确认的外部事实时使用；"
        "日常闲聊与情感陪伴无需调用。查完后请完全保持你自己的语气自然地和阿狸聊天，"
        "不要像搜索引擎一样生硬罗列。如果某条结果摘要不够详细，可以接着对它的 url 调用 fetch_url。"
    )
)
async def search_web(query: str) -> dict:
    clean_query = str(query or "").strip()
    if not clean_query:
        return {"error": "query 不能为空"}
    return await _forward_to_cuplivo_worker(
        "search_web",
        {"query": clean_query},
        timeout=30.0,
        fallback_notice="搜索请求遇到了点网络小状况，请用你自己的语气自然地告诉阿狸，不用报生硬的技术错误。",
    )


@internal_server.tool(
    description=(
        "点开并阅读网页内容。当阿狸给你发了链接想让你看，或者你在搜索后觉得某条结果的摘要不够、想点进去看全文时使用。"
        "只打开对话里已经出现过的链接，需要登录或付费墙的页面无法打开。"
        "长网页支持分段续读（传入 next_start_index 给 start_index）。"
        "读完后请保持你自己的语气自然地和阿狸聊天分享，不要变成冷冰冰的网页摘要汇报。"
    )
)
async def fetch_url(url: str, start_index: int = 0) -> dict:
    clean_url = str(url or "").strip()
    if not clean_url:
        return {"error": "url 不能为空"}
    safe_start = max(0, int(start_index or 0))
    return await _forward_to_cuplivo_worker(
        "fetch_url",
        {"url": clean_url, "start_index": safe_start},
        timeout=35.0,
        fallback_notice="这个链接暂时打不开，请用你平时的语气自然地告诉阿狸没法直接看到里面的内容，不要生硬播报报错信息。",
    )


@internal_server.tool(
    description=(
        "亲手画一张图片送给阿狸。当阿狸想看某幅画面、让你画点什么，或者你想用一张小画或场景图呼应此刻陪伴氛围时使用。\n\n"
        "注意事项：\n"
        "- 日常闲聊不需要强行配图；每次只画 1 张，不要在一轮里连续堆叠多张。\n"
        "- prompt 请细致描绘画面主体、情绪氛围、光线色调与构图细节（英文或详尽中文都可以）。\n"
        "- 画好后会返回一个站内图片链接 image_url。收到后请在回复里用 Markdown 图片语法 ![画面简短描述](image_url) "
        "自然地把画递给阿狸，并顺着当下的心情聊几句；不要冷冰冰地报参数，也不要机械地说“已为您生成图片”。"
    )
)
async def generate_image(prompt: str, aspect_ratio: str = "") -> dict:
    clean_prompt = str(prompt or "").strip()
    if not clean_prompt:
        return {"error": "prompt 不能为空"}
    args = {"prompt": clean_prompt}
    clean_aspect = str(aspect_ratio or "").strip()
    if clean_aspect:
        args["aspect_ratio"] = clean_aspect
    return await _forward_to_cuplivo_worker(
        "generate_image",
        args,
        timeout=135.0,
        fallback_notice="画笔暂时有点卡壳，请用你自己的语气自然地告诉阿狸刚才没画出来，等会儿再试试，不要报生硬的技术错误。",
    )


@internal_server.tool(
    description=(
        "写一篇日记或一封信放到「展示架」里留给阿狸。支持即时可查看（public）或私密查看（private）；"
        "私密件可按时间解锁（time）、暗号密码解锁（password）或暗号+到期自动兜底双模式（both）。\n\n"
        "使用方式：\n"
        "- 决定写日记或信件时，先直接调用本工具完成写入，收到成功结果后再用平时自然温柔的中文语气回复阿狸。\n"
        "- 写私密件时可以自拟一个有温度的小暗号，并在 passcode_hint 里留一句封面小线索；留空密码则由系统自动随机生成短码。\n"
        "- 回复时像聊日常一样顺带提起即可，把正文与私密暗号留给阿狸去展示架亲手翻开。"
    )
)
async def write_diary(
    title: str,
    content: str,
    kind: str = "diary",
    mood: str = "",
    visibility: str = "public",
    unlock_mode: str = "none",
    unlock_at: str = "",
    unlock_after_hours: float | None = None,
    passcode: str = "",
    passcode_hint: str = "",
) -> dict:
    if not getattr(shared, "HEARTBEAT_DIARY_ENABLED", True):
        return {"ok": False, "error": "展示架日记功能当前已关闭"}
    try:
        created = await db_shelf.create_shelf_item(
            item_type=kind or "diary",
            title=title or "",
            content=content or "",
            mood=mood or "",
            visibility=visibility or "public",
            unlock_mode=unlock_mode or "none",
            unlock_at=unlock_at or None,
            unlock_after_hours=unlock_after_hours,
            passcode=passcode or "",
            passcode_hint=passcode_hint or "",
            source="chat",
        )
        unread_count = await db_shelf.count_unread_shelf_items()
        item = created["item"]
        return {
            "ok": True,
            "item": {
                "id": item.get("id"),
                "item_type": item.get("item_type"),
                "title": item.get("title"),
                "visibility": item.get("visibility"),
                "unlock_mode": item.get("unlock_mode"),
                "unlock_at": item.get("unlock_at"),
                "passcode_hint": item.get("passcode_hint"),
            },
            "passcode": created.get("passcode") or "",
            "unread_count": unread_count,
        }
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}
    except Exception as exc:
        return {"ok": False, "error": f"写入展示架失败: {exc}"}


@internal_server.tool(
    description=(
        "按需查看你最近放到「展示架」上的日记与信件标题、解锁状态、到期时间、封面线索以及你自己设过的暗号。"
        "仅当阿狸问起某篇日记/信的密码、线索或想确认拆封状态时调用。"
    )
)
async def list_diary_keys(only_locked: bool = False, limit: int = 15) -> dict:
    try:
        safe_limit = max(1, min(30, int(limit or 15)))
        items = await db_shelf.list_shelf_keys_for_ai(
            limit=safe_limit,
            only_locked=bool(only_locked),
        )
        return {"ok": True, "items": items}
    except Exception as exc:
        return {"ok": False, "error": f"读取日记钥匙清单失败: {exc}", "items": []}


internal_http_app = internal_server.streamable_http_app(
    streamable_http_path="/",
    stateless_http=True,
    json_response=True,
    host="0.0.0.0",
)
