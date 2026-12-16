"""Unit tests for Gemini Decision 2 reranking (AI Studio / Vertex AI / OpenRouter),
companion prompt framing ("阿狸"), 429 cooldown circuit breaker, and zero-overhead fallback.
"""

import json
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import httpx

import memory_pipeline
import recall_rerank
import shared


class TestDecision2Rerank(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.orig_rerank_base = shared.RERANK_BASE_URL
        self.orig_rerank_key = shared.RERANK_API_KEY
        self.orig_rerank_model = shared.RERANK_MODEL
        self.orig_mem_rerank = shared.MEMORY_RERANK_ENABLED
        self.orig_conv_rerank = shared.CONVERSATION_RERANK_ENABLED
        self.orig_emb_base = shared.EMBEDDING_BASE_URL
        self.orig_emb_key = shared.EMBEDDING_API_KEY
        self.orig_api_base = shared.API_BASE_URL
        self.orig_api_key = shared.API_KEY
        recall_rerank.reset_cooldowns()

    def tearDown(self):
        shared.RERANK_BASE_URL = self.orig_rerank_base
        shared.RERANK_API_KEY = self.orig_rerank_key
        shared.RERANK_MODEL = self.orig_rerank_model
        shared.MEMORY_RERANK_ENABLED = self.orig_mem_rerank
        shared.CONVERSATION_RERANK_ENABLED = self.orig_conv_rerank
        shared.EMBEDDING_BASE_URL = self.orig_emb_base
        shared.EMBEDDING_API_KEY = self.orig_emb_key
        shared.API_BASE_URL = self.orig_api_base
        shared.API_KEY = self.orig_api_key
        recall_rerank.reset_cooldowns()

    def test_protocol_detection_and_model_normalization(self):
        self.assertEqual(
            recall_rerank.detect_rerank_protocol("https://generativelanguage.googleapis.com/v1beta/decisions"),
            "google_ai_studio",
        )
        self.assertEqual(
            recall_rerank.detect_rerank_protocol(
                "https://us-central1-aiplatform.googleapis.com/v1/projects/my-proj/locations/us-central1/endpoints/openapi/chat/completions"
            ),
            "vertex_ai",
        )
        self.assertEqual(
            recall_rerank.detect_rerank_protocol("https://openrouter.ai/api/v1/decisions"),
            "openrouter",
        )
        self.assertEqual(
            recall_rerank.detect_rerank_protocol("https://api.siliconflow.cn/v1"),
            "standard",
        )
        self.assertEqual(
            recall_rerank.normalize_decision_model("google/gemini-decision-2", "google_ai_studio"),
            "gemini-decision-2",
        )
        self.assertEqual(
            recall_rerank.normalize_decision_model("google/gemini-decision-2", "vertex_ai"),
            "gemini-decision-2",
        )
        self.assertEqual(
            recall_rerank.normalize_decision_model("gemini-decision-2", "openrouter"),
            "google/gemini-decision-2",
        )
        self.assertEqual(
            recall_rerank.build_vertex_decisions_url(
                "https://us-central1-aiplatform.googleapis.com/v1/projects/demo-proj/locations/us-central1/endpoints/openapi/chat/completions"
            ),
            "https://aiplatform.googleapis.com/v1beta1/projects/demo-proj/locations/global/decisions",
        )

    def test_companion_prompt_uses_ali_and_filters_low_probability(self):
        candidates = [
            {"id": 1, "content": "阿狸周四晚上有普拉提课", "event_date": "2026-12-10"},
            {"id": 2, "content": "阿狸昨天说膝盖有点酸", "event_date": "2026-12-15"},
            {"id": 3, "content": "去超市买了洗洁精", "event_date": "2026-11-01"},
        ]
        body = recall_rerank.google_ai_studio_request_body(
            "gemini-decision-2", "今晚去上课膝盖还有点不舒服", candidates, "memory"
        )
        state = json.loads(body["input"])
        self.assertIn("阿狸", state["scene"])
        self.assertIn("阿狸", state["note"])
        self.assertEqual(state["relevance_criteria"], recall_rerank.CRITERIA)
        self.assertEqual(state["gate_criteria"], recall_rerank.GATE_CRITERIA)
        self.assertEqual(state["ali_message"], "今晚去上课膝盖还有点不舒服")
        self.assertIn("阿狸", body["questions"]["c1"]["instructions"])
        self.assertIn("relevance_criteria", body["questions"]["c1"]["instructions"])
        self.assertNotIn("criteria", body["questions"]["c1"])
        self.assertIn("阿狸", body["questions"]["gate"]["instructions"])
        self.assertNotIn("criteria", body["questions"]["gate"])

        # Decision 2 returns `probability`; low-score candidate (< 0.5) must be filtered out
        picked, gate = recall_rerank.pick(
            {
                "gate": {"type": "noul", "probability": 0.94},
                "c1": {"type": "noul", "probability": 0.82},
                "c2": {"type": "noul", "probability": 0.95},
                "c3": {"type": "noul", "probability": 0.12},
            },
            3,
        )
        self.assertAlmostEqual(gate, 0.94)
        self.assertEqual(picked, [1, 0])  # sorted desc, c3 filtered out

        # Backwards compatibility with legacy `noul` field
        picked_legacy, gate_legacy = recall_rerank.pick(
            {
                "gate": {"type": "noul", "noul": 0.80},
                "c1": {"type": "noul", "noul": 0.70},
                "c2": {"type": "noul", "noul": 0.20},
                "c3": {"type": "noul", "noul": 0.10},
            },
            3,
        )
        self.assertAlmostEqual(gate_legacy, 0.80)
        self.assertEqual(picked_legacy, [0])

    @patch("httpx.AsyncClient.post")
    async def test_google_ai_studio_flow(self, mock_post):
        shared.RERANK_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/decisions"
        shared.RERANK_API_KEY = "AIza-test-key"

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.raise_for_status = MagicMock()
        mock_resp.json.return_value = {
            "model": "gemini-decision-2",
            "answers": {
                "gate": {"type": "noul", "probability": 0.91},
                "c1": {"type": "noul", "probability": 0.88},
                "c2": {"type": "noul", "probability": 0.15},
            },
        }
        mock_post.return_value = mock_resp

        candidates = [
            {"id": 101, "content": "阿狸最近在喝桂花乌龙"},
            {"id": 102, "content": "修过一次打印机"},
        ]
        res = await recall_rerank.rerank("google/gemini-decision-2", "帮我选杯茶", candidates, "memory")
        self.assertEqual([c["id"] for c in res], [101])

        called_url = mock_post.call_args.args[0]
        called_headers = mock_post.call_args.kwargs["headers"]
        called_json = mock_post.call_args.kwargs["json"]
        self.assertEqual(called_url, "https://generativelanguage.googleapis.com/v1beta/decisions")
        self.assertEqual(called_headers.get("x-goog-api-key"), "AIza-test-key")
        self.assertEqual(called_json["model"], "gemini-decision-2")
        self.assertIsInstance(called_json["input"], str)

    @patch("shared.get_vertex_access_token", return_value="ya29.fake-vertex-token")
    @patch("httpx.AsyncClient.post")
    async def test_vertex_ai_flow_without_api_key(self, mock_post, _mock_token):
        shared.RERANK_BASE_URL = (
            "https://us-central1-aiplatform.googleapis.com/v1/projects/pawwake-prod/"
            "locations/us-central1/endpoints/openapi/chat/completions"
        )
        shared.RERANK_API_KEY = ""

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.raise_for_status = MagicMock()
        mock_resp.json.return_value = {
            "answers": {
                "gate": {"type": "noul", "probability": 0.89},
                "c1": {"type": "noul", "probability": 0.87},
            },
        }
        mock_post.return_value = mock_resp

        res = await recall_rerank.rerank("gemini-decision-2", "今天天气", [{"id": 1, "content": "南京下雨"}], "memory")
        self.assertEqual([c["id"] for c in res], [1])
        self.assertEqual(
            mock_post.call_args.args[0],
            "https://aiplatform.googleapis.com/v1beta1/projects/pawwake-prod/locations/global/decisions",
        )
        self.assertEqual(mock_post.call_args.kwargs["headers"]["Authorization"], "Bearer ya29.fake-vertex-token")
        self.assertEqual(mock_post.call_args.kwargs["json"]["model"], "gemini-decision-2")
        self.assertIsInstance(mock_post.call_args.kwargs["json"]["input"], str)
        self.assertNotIn("contents", mock_post.call_args.kwargs["json"])

    @patch("httpx.AsyncClient.post")
    async def test_openrouter_v1_decisions_flow(self, mock_post):
        shared.RERANK_BASE_URL = "https://openrouter.ai/api/v1/decisions"
        shared.RERANK_API_KEY = "sk-or-test"

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.raise_for_status = MagicMock()
        mock_resp.json.return_value = {
            "model": "google/gemini-decision-2",
            "answers": {
                "gate": {"type": "noul", "probability": 0.25},
                "c1": {"type": "noul", "probability": 0.25},
            },
        }
        mock_post.return_value = mock_resp

        res = await recall_rerank.rerank("gemini-decision-2", "随便聊聊", [{"id": 1, "content": "无关记忆"}], "memory")
        # Gate triggered (<0.5) -> valid empty list (not None fallback!)
        self.assertEqual(res, [])
        self.assertEqual(mock_post.call_args.args[0], "https://openrouter.ai/api/v1/decisions")
        self.assertEqual(mock_post.call_args.kwargs["json"]["model"], "google/gemini-decision-2")
        self.assertEqual(mock_post.call_args.kwargs["json"]["provider"]["zdr"], True)

    @patch("httpx.AsyncClient.post")
    async def test_429_triggers_cooldown_and_skips_subsequent_calls(self, mock_post):
        shared.RERANK_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/decisions"
        shared.RERANK_API_KEY = "AIza-test-key"

        req = httpx.Request("POST", "https://generativelanguage.googleapis.com/v1beta/decisions")
        resp_429 = httpx.Response(429, headers={"Retry-After": "45"}, request=req)
        mock_post.return_value = resp_429

        candidates = [{"id": 1, "content": "阿狸喜欢的电影"}]
        first = await recall_rerank.rerank("gemini-decision-2", "看什么电影", candidates, "memory")
        self.assertIsNone(first)
        self.assertEqual(mock_post.call_count, 1)

        # Second call during cooldown must return None immediately without hitting network
        second = await recall_rerank.rerank("gemini-decision-2", "看什么电影", candidates, "memory")
        self.assertIsNone(second)
        self.assertEqual(mock_post.call_count, 1)

    async def test_memory_pipeline_fallback_reuses_candidates_without_second_search(self):
        shared.MEMORY_RERANK_ENABLED = True
        shared.RERANK_MODEL = "gemini-decision-2"

        fake_rows = [
            {"id": 1, "content": "记忆A"},
            {"id": 2, "content": "记忆B"},
            {"id": 3, "content": "记忆C"},
        ]
        mock_search = AsyncMock(return_value={"results": fake_rows, "keywords": [], "diag": {}})
        with patch("memory_pipeline.db_memories.search_memories", new=mock_search), patch(
            "memory_pipeline.recall_rerank.rerank", new=AsyncMock(return_value=None)
        ):
            result = await memory_pipeline._search_memories_for_injection("测试问题", limit=2)
            self.assertEqual([r["id"] for r in result], [1, 2])
            # Crucial: search_memories must only be called ONCE (zero extra DB/embedding fallback cost)
            self.assertEqual(mock_search.await_count, 1)

    async def test_dashboard_allows_vertex_rerank_without_api_key(self):
        from starlette.requests import Request
        from routes.dashboard import save_settings

        req_data = {
            "MEMORY_RERANK_ENABLED": True,
            "RERANK_MODEL": "gemini-decision-2",
            "RERANK_BASE_URL": "https://aiplatform.googleapis.com/v1beta1/projects/demo/locations/global/decisions",
            "RERANK_API_KEY": "",
        }
        scope = {
            "type": "http",
            "method": "PUT",
            "path": "/api/settings",
            "headers": [(b"content-type", b"application/json")],
        }
        req = Request(scope)
        req._json = req_data
        with patch("db.core.set_gateway_config", new=AsyncMock()):
            res = await save_settings(req)
            self.assertEqual(res.get("status"), "ok")


if __name__ == "__main__":
    unittest.main()
