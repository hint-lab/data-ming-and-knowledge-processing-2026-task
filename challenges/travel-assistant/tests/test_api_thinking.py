"""Request regression: provider-specific thinking parameters."""
import json
import unittest
from unittest.mock import patch
import httpx
from server import llm


class ApiThinkingTests(unittest.IsolatedAsyncioTestCase):
    async def payload(self, model, thinking="disabled"):
        captured = []
        original = httpx.AsyncClient

        def respond(request):
            captured.append(json.loads(request.content))
            return httpx.Response(200, json={"choices": [{"message": {"content": '{"ok":true}'}}]})

        def client(**kwargs):
            return original(transport=httpx.MockTransport(respond), **kwargs)

        with patch.object(llm, "_api_configured", return_value=True), \
             patch.object(llm, "API_BASE_URL", "https://example.invalid/v1"), \
             patch.object(llm, "API_KEY", "test-only"), \
             patch.object(llm, "API_MODEL", model), \
             patch.object(llm, "DEEPSEEK_THINKING", thinking), \
             patch.object(llm, "_api_verified", False), patch.object(llm, "_api_error", None), \
             patch.object(llm.httpx, "AsyncClient", side_effect=client):
            result = [s async for s in llm._api_chat([{"role":"user","content":"JSON"}], 0.1, 700)]
        self.assertEqual(result, ['{"ok":true}'])
        self.assertEqual(captured[0]["max_tokens"], 700)
        return captured[0]

    async def test_deepseek_official_thinking_payload(self):
        cases = (
            ("disabled", "disabled", None),
            ("low", "enabled", "low"),
            ("high", "enabled", "high"),
            ("max", "enabled", "max"),
            ("invalid", "disabled", None),
        )
        for configured, switch, effort in cases:
            with self.subTest(configured=configured):
                body = await self.payload("deepseek-flash", configured)
                self.assertEqual(body["thinking"], {"type": switch})
                self.assertNotIn("enable_thinking", body)
                self.assertNotIn("chat_template_kwargs", body)
                if effort is None:
                    self.assertNotIn("reasoning_effort", body)
                else:
                    self.assertEqual(body["reasoning_effort"], effort)

    async def test_qwen_template_switch_and_other_model_payload(self):
        qwen = await self.payload("qwen3.8-27b")
        self.assertFalse(qwen["enable_thinking"])
        self.assertEqual(qwen["chat_template_kwargs"], {"enable_thinking": False})
        self.assertNotIn("thinking", qwen)
        self.assertNotIn("reasoning_effort", qwen)

        other = await self.payload("another-model")
        self.assertFalse(other["enable_thinking"])
        self.assertNotIn("chat_template_kwargs", other)
        self.assertNotIn("thinking", other)


if __name__ == "__main__":
    unittest.main()
