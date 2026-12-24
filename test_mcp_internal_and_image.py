"""Tests for /mcp-internal endpoint isolation, Worker forwarding, and memory extractor image sanitization."""

import os
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import agy_bridge
import auth
import mcp_server
import memory_extractor
import shared
from agy_box.mcp_proxy import LocalMcpProxy


class TestMcpInternalAndImageSanitization(unittest.IsolatedAsyncioTestCase):
    async def test_mcp_and_mcp_internal_tool_isolation(self):
        official_tools = {t.name for t in await mcp_server.server.list_tools()}
        internal_tools = {t.name for t in await mcp_server.internal_server.list_tools()}

        # 官端 /mcp 保持纯净：有投递和摘要，绝无 fetch_url / search_web / generate_image
        self.assertIn("deliver_to_frontend", official_tools)
        self.assertIn("get_memory_summary", official_tools)
        self.assertNotIn("fetch_url", official_tools)
        self.assertNotIn("search_web", official_tools)
        self.assertNotIn("generate_image", official_tools)

        # 自家 /mcp-internal：剔除官端专属工具，保留全部记忆运维与小红书，补齐三件套
        self.assertNotIn("deliver_to_frontend", internal_tools)
        self.assertNotIn("get_memory_summary", internal_tools)
        for required in (
            "add_memory",
            "search_memories",
            "list_recent_memories",
            "get_memory",
            "update_memory",
            "delete_memory",
            "restore_memory",
            "pin_memory",
            "unpin_memory",
            "recall_conversation_snippets",
            "read_xiaohongshu_note",
            "browse_xiaohongshu",
            "get_xiaohongshu_user_notes",
            "search_web",
            "fetch_url",
            "generate_image",
            "get_journal_page_guide",
        ):
            self.assertIn(required, internal_tools)
        self.assertIn("get_journal_page_guide", official_tools)

    async def test_internal_mcp_auth_blocks_oauth_derived_token(self):
        self.assertTrue(auth.is_internal_mcp_path("/mcp-internal"))
        self.assertTrue(auth.is_internal_mcp_path("/mcp-internal/"))
        self.assertFalse(auth.is_internal_mcp_path("/mcp"))

        async def _dummy_next(req):
            return "ALLOWED"

        def _make_req(bearer: str = "", gateway_key: str = ""):
            req = MagicMock()
            req.scope = {"path": "/mcp-internal/"}
            req.method = "POST"
            headers = {}
            if bearer:
                headers["Authorization"] = f"Bearer {bearer}"
            if gateway_key:
                headers["X-Gateway-Key"] = gateway_key
            req.headers = headers
            return req

        with patch.object(shared, "GATEWAY_SECRET", "master-secret-123"), \
             patch.dict(os.environ, {"AGY_MCP_BEARER_TOKEN": "agy-internal-tok-999"}):
            derived = auth.create_derived_token()
            # OAuth 派生令牌不能访问 /mcp-internal
            res_derived = await auth.gateway_auth_middleware(_make_req(bearer=derived), _dummy_next)
            self.assertEqual(getattr(res_derived, "status_code", None), 401)

            # AGY 独立令牌放行
            res_agy = await auth.gateway_auth_middleware(_make_req(bearer="agy-internal-tok-999"), _dummy_next)
            self.assertEqual(res_agy, "ALLOWED")

            # 主密钥放行
            res_gw = await auth.gateway_auth_middleware(_make_req(gateway_key="master-secret-123"), _dummy_next)
            self.assertEqual(res_gw, "ALLOWED")

    async def test_internal_generate_image_forwards_to_cuplivo_worker(self):
        fake_resp = MagicMock()
        fake_resp.status_code = 200
        fake_resp.json.return_value = {
            "success": True,
            "result_text": '{"image_url": "/api/media/gen/20261215/abcdef1234.png", "notice": "画好啦"}',
        }

        mock_client = AsyncMock()
        mock_client.post.return_value = fake_resp
        mock_cm = AsyncMock()
        mock_cm.__aenter__.return_value = mock_client

        with patch.object(shared, "CUPLIVO_ORIGIN", "https://cuplivo.test"), \
             patch.object(shared, "GATEWAY_SECRET", "gw-secret"), \
             patch("mcp_server.httpx.AsyncClient", return_value=mock_cm):
            res = await mcp_server.generate_image(prompt="warm sunset balcony", aspect_ratio="3:4")

        self.assertEqual(res["image_url"], "/api/media/gen/20261215/abcdef1234.png")
        call_args = mock_client.post.call_args
        self.assertEqual(call_args.args[0], "https://cuplivo.test/api/heartbeat/tool-exec")
        self.assertEqual(call_args.kwargs["json"]["tool_name"], "generate_image")
        self.assertEqual(call_args.kwargs["json"]["arguments"]["aspect_ratio"], "3:4")

    def test_memory_extractor_sanitizes_generated_image_markdown(self):
        raw = "阿狸你看，我给你画了一张：\n![夕阳下的橘猫](/api/media/gen/20261215/0123456789abcdef.png)\n喜欢吗？"
        cleaned = memory_extractor._content_to_text(raw)
        self.assertNotIn("/api/media/gen/", cleaned)
        self.assertIn("[绘制的画面：夕阳下的橘猫]", cleaned)
        self.assertIn("喜欢吗？", cleaned)

        raw_no_alt = "![](/api/media/gen/20261215/deadbeef.webp)"
        self.assertEqual(memory_extractor._content_to_text(raw_no_alt), "[绘制的画面]")

    def test_agy_bridge_declared_tools_and_proxy_timeout(self):
        self.assertIn("fetch_url", agy_bridge.PAWWAKE_MCP_TOOLS)
        self.assertIn("search_web", agy_bridge.PAWWAKE_MCP_TOOLS)
        self.assertIn("generate_image", agy_bridge.PAWWAKE_MCP_TOOLS)
        self.assertIn("get_journal_page_guide", agy_bridge.PAWWAKE_MCP_TOOLS)
        self.assertIn("get_pencil_case_guide", agy_bridge.PAWWAKE_MCP_TOOLS)
        self.assertIn("get_chibi_studio_guide", agy_bridge.PAWWAKE_MCP_TOOLS)
        proxy = LocalMcpProxy("https://example.com/mcp-internal", "tok")
        self.assertGreaterEqual(proxy.timeout, 150.0)

    async def test_get_journal_page_guide_returns_guide_and_optional_example(self):
        res_full = await mcp_server.get_journal_page_guide(include_example=True)
        self.assertEqual(res_full["code_fence"], "journal-page")
        self.assertEqual(res_full["canvas_size"], "1080x1440")
        self.assertIn("WJ.kit", res_full["guide"])
        self.assertIn("阿狸", res_full["guide"])
        self.assertIn("example_scene", res_full)
        self.assertIn("kit.finish", res_full["example_scene"])

        res_brief = await mcp_server.get_journal_page_guide(include_example=False)
        self.assertIn("guide", res_brief)
        self.assertNotIn("example_scene", res_brief)

    async def test_get_chibi_studio_guide_and_folding(self):
        import partition_engine

        res_full = await mcp_server.get_chibi_studio_guide(include_example=True)
        self.assertEqual(res_full["code_fence"], "chibi-studio")
        self.assertEqual(res_full["format"], "json")
        self.assertIn("小狐狸1", res_full["guide"])
        self.assertIn("阿狸", res_full["guide"])
        self.assertIn("example_scene", res_full)
        self.assertIn("characters", res_full["example_scene"])

        res_brief = await mcp_server.get_chibi_studio_guide(include_example=False)
        self.assertIn("guide", res_brief)
        self.assertNotIn("example_scene", res_brief)

        folded = partition_engine.fold_all_interactive_ui_blocks(
            '给你画一张：\n```chibi-studio\n{"title": "晚安贴贴", "characters": []}\n```\n喜欢吗？'
        )
        self.assertIn("[曾绘制小动物拍立得：晚安贴贴（源码已折叠）]", folded)
        self.assertNotIn('"characters"', folded)


if __name__ == "__main__":
    unittest.main()
