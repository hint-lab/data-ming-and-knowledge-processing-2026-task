"""Hybrid provider fallback tests; no network or GGUF model required."""
import unittest
from unittest.mock import patch

from server import llm


async def _failed_api(*args, **kwargs):
    raise llm.LLMUnavailableError("API timeout")
    yield ""  # make this an async generator, matching _api_chat's contract


class HybridLLMTests(unittest.IsolatedAsyncioTestCase):
    async def test_hybrid_falls_back_to_local_after_api_error(self):
        with patch.object(llm, "LLM_PROVIDER", "hybrid"), \
             patch.object(llm, "_api_configured", return_value=True), \
             patch.object(llm, "_api_chat", new=_failed_api), \
             patch.object(llm, "_chat_sync", return_value="local answer"):
            answer = await llm.chat([{"role": "user", "content": "plan"}])
        self.assertEqual(answer, "local answer")

    async def test_api_only_does_not_silently_switch_to_local(self):
        with patch.object(llm, "LLM_PROVIDER", "api"), \
             patch.object(llm, "_api_configured", return_value=True), \
             patch.object(llm, "_api_chat", new=_failed_api), \
             patch.object(llm, "_chat_sync", return_value="should not be used"):
            with self.assertRaises(llm.LLMUnavailableError):
                await llm.chat([{"role": "user", "content": "plan"}])


if __name__ == "__main__":
    unittest.main()
