"""二阶段语音后端单测：Pawwake 轻量转写 + AGY 音频透传 + 记忆提取清洗。"""

import base64
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

import agy_bridge
import main
import memory_extractor
from agy_box.session_manager import AcpSession


class VoiceAndAgyAudioTests(unittest.IsolatedAsyncioTestCase):
    def test_build_agy_turn_payload_extracts_input_audio_without_breaking_turn_hashes(self):
        fake_b64 = base64.b64encode(b"RIFF\x00\x00\x00\x00WAVEfmt ").decode("ascii")
        messages = [
            {"role": "system", "content": "你是陪伴阿狸的伙伴"},
            {"role": "user", "content": '[语音 8"｜语气轻快] 早安呀'},
            {"role": "assistant", "content": "早安阿狸！"},
            {
                "role": "user",
                "content": [
                    {"type": "input_audio", "input_audio": {"data": fake_b64, "format": "wav"}},
                    {"type": "text", "text": "（阿狸发来了一段语音，请直接听语气和内容自然回复）"},
                ],
            },
        ]

        payload = agy_bridge.build_agy_turn_payload(
            messages,
            session_id="conv_voice_test",
            model="agy/gemini-3.1-pro",
            thought_level="high",
            turn_id="turn_1",
        )

        self.assertEqual(len(payload["audios"]), 1)
        self.assertEqual(payload["audios"][0]["mime_type"], "audio/wav")
        self.assertEqual(payload["audios"][0]["data"], fake_b64)
        self.assertIn("阿狸发来了一段语音", payload["prompt_text"])
        # 历史仅含前两轮纯文本，绝不含音频 base64，保证 AGY session 缓存命中
        self.assertEqual(len(payload["history_turns"]), 2)
        self.assertEqual(len(payload["turn_hashes"]), 2)

    async def test_agy_acp_session_sends_audio_block_only_when_supported(self):
        sent_messages = []

        async def fake_send(msg):
            sent_messages.append(msg)

        async def fake_read(timeout=None):
            return {"id": 1, "result": {}}

        sess = AcpSession(
            agy_bin="agy",
            session_id="s1",
            system_hash="h1",
            turn_hashes=[],
            work_dir="/tmp",
            loopback_mcp_url="http://127.0.0.1:9999/mcp",
        )
        sess.acp_session_id = "acp-1"
        sess.supports_audio = True
        sess._send = fake_send
        sess._read_message = fake_read

        emitted = []

        async def emit(ev):
            emitted.append(ev)

        await sess.prompt(
            turn_id="t1",
            prompt_text="听听阿狸说话",
            images=[],
            audios=[{"mime_type": "audio/wav", "data": "QUJD"}],
            emit=emit,
        )
        prompt_blocks = sent_messages[0]["params"]["prompt"]
        self.assertEqual(len(prompt_blocks), 2)
        self.assertEqual(prompt_blocks[1], {"type": "audio", "mimeType": "audio/wav", "data": "QUJD"})

        # 当 CLI 未声明 supports_audio 时安全降级，仅发 text 块
        sent_messages.clear()
        sess.supports_audio = False
        sess.next_id = 0
        await sess.prompt(
            turn_id="t2",
            prompt_text="听听阿狸说话",
            images=[],
            audios=[{"mime_type": "audio/wav", "data": "QUJD"}],
            emit=emit,
        )
        prompt_blocks_fallback = sent_messages[0]["params"]["prompt"]
        self.assertEqual(len(prompt_blocks_fallback), 1)
        self.assertEqual(prompt_blocks_fallback[0]["type"], "text")

    def test_memory_extractor_sanitizes_audio_blocks_and_voice_duration(self):
        # 1) 当轮含 input_audio 时，安全替换为 [阿狸语音]（绝不泄露 base64）
        multi = [
            {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}},
            {"type": "text", "text": "（阿狸发来了一段语音）"},
        ]
        self.assertEqual(memory_extractor._content_to_text(multi), "[阿狸语音]\n（阿狸发来了一段语音）")

        # 2) 历史转写消息清洗掉秒数，保留语气与正文
        self.assertEqual(
            memory_extractor._content_to_text('[语音 14"｜有点疲惫] 今天加班好累啊'),
            "[阿狸语音｜有点疲惫] 今天加班好累啊",
        )
        self.assertEqual(
            memory_extractor._content_to_text('[语音 5"] 明天三点开会'),
            "[阿狸语音] 明天三点开会",
        )

    def test_voice_transcribe_endpoint_retries_429_and_parses_json(self):
        fake_b64 = base64.b64encode(b"RIFF1234WAVEfmt ").decode("ascii")
        resp_429 = MagicMock(status_code=429)
        resp_200 = MagicMock(status_code=200)
        resp_200.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": '{"transcript":"刚才看到一只橘猫","tone":"带着笑意"}'
                    }
                }
            ]
        }

        mock_post = AsyncMock(side_effect=[resp_429, resp_200])
        with (
            patch("auth.get_gateway_secrets", return_value=["test-secret"]),
            patch("shared.API_BASE_URL", "https://example.test/v1/chat/completions"),
            patch("shared.API_KEY", "test-key"),
            patch("shared.post_chat_completion", mock_post),
            patch("routes.voice.asyncio.sleep", new=AsyncMock()),
        ):
            client = TestClient(main.app)
            res = client.post(
                "/api/voice/transcribe",
                headers={"X-Gateway-Key": "test-secret"},
                json={"audio_base64": fake_b64, "mime_type": "audio/wav", "duration": 6},
            )

        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertTrue(data["success"])
        self.assertEqual(data["transcript"], "刚才看到一只橘猫")
        self.assertEqual(data["tone"], "带着笑意")
        self.assertEqual(mock_post.await_count, 2)


if __name__ == "__main__":
    unittest.main()
