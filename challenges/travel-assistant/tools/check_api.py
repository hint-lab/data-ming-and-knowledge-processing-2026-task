"""Small live API smoke test; prints no credentials or conversation history."""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from server import llm


async def main():
    messages = [{"role": "user", "content": "Reply with OK only."}]
    answer = await llm.chat(messages, temperature=0, max_tokens=128)
    assert answer.strip() == "OK", "Unexpected normal answer"
    streamed = "".join([s async for s in llm.chat_stream(messages, temperature=0, max_tokens=128)])
    assert streamed.strip() == "OK", "Unexpected streaming answer"
    result = await llm.chat(
        [{"role": "user", "content": 'Return only JSON: {"destination":"Hangzhou","days":2}'}],
        temperature=0, max_tokens=128,
    )
    assert llm.extract_json(result) == {"destination": "Hangzhou", "days": 2}
    print("PASS: normal chat, streaming chat, structured JSON")
    print(llm.llm_status())


if __name__ == "__main__":
    asyncio.run(main())
