"""Local LLM via llama-cpp-python (design doc §7).

- Main model: Qwen3.5-4B + mmproj, fully offloaded to GPU (n_gpu_layers=-1).
- Embedder: Qwen3-Embedding-0.6B, separate instance.
- Main-model calls are serialized through a lock (llama.cpp single instance
  is not thread-safe); embedding calls use their own instance.
- Graceful degradation: if model files are missing or loading fails, a
  deterministic MockLLM keeps the whole pipeline runnable (Tasks 1-11 验收不依赖 GPU).
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import site
import threading
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional

from dotenv import load_dotenv
import httpx

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

MOCK_MODE = os.getenv("MOCK_MODE", "true").strip().lower() in ("1", "true", "yes")

MODEL_DIR = BASE_DIR / "models"
MAIN_GGUF = MODEL_DIR / "Qwen3.5-4B-Q4_K_M" / "Qwen3.5-4B-Q4_K_M.gguf"
MMPROJ_GGUF = MODEL_DIR / "Qwen3.5-4B-Q4_K_M" / "mmproj-F16.gguf"
EMBED_GGUF = MODEL_DIR / "Qwen3-Embedding-0.6B-Q8_0.gguf"

N_CTX = int(os.getenv("LLM_NCTX", "32768"))
N_GPU_LAYERS = int(os.getenv("LLM_GPU_LAYERS", "-1"))
N_BATCH = int(os.getenv("LLM_NBATCH", "512"))
LLM_DISABLED = os.getenv("LLM_DISABLE", "").strip().lower() in ("1", "true", "yes")
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "hybrid").strip().lower()
if LLM_PROVIDER not in {"local", "api", "hybrid"}:
    LLM_PROVIDER = "hybrid"
_active_provider = "none"
API_BASE_URL = os.getenv("OPENAI_BASE_URL", "").rstrip("/")
API_KEY = os.getenv("OPENAI_API_KEY", "")
API_MODEL = os.getenv("OPENAI_MODEL", "")
DEEPSEEK_THINKING = os.getenv("DEEPSEEK_THINKING", "disabled").strip().lower()
if DEEPSEEK_THINKING not in {"disabled", "low", "high", "max"}:
    DEEPSEEK_THINKING = "disabled"
_api_verified = False
_api_error: Optional[str] = None


def _api_configured() -> bool:
    return bool(API_BASE_URL and API_KEY and API_MODEL) and not LLM_DISABLED


async def _api_chat(messages, temperature, max_tokens, stop=None, stream=False):
    """Yield only answer content; never expose provider reasoning or credentials."""
    global _api_verified, _api_error
    if not _api_configured():
        raise LLMUnavailableError("API configuration missing or LLM disabled")
    payload = dict(model=API_MODEL, messages=messages, temperature=temperature,
                   max_tokens=max_tokens, stream=stream, enable_thinking=False)
    if API_MODEL.lower().startswith("deepseek-"):
        payload.pop("enable_thinking")
        thinking = DEEPSEEK_THINKING if DEEPSEEK_THINKING in {"disabled", "low", "high", "max"} else "disabled"
        payload["thinking"] = {"type": "disabled" if thinking == "disabled" else "enabled"}
        if thinking != "disabled":
            payload["reasoning_effort"] = thinking
    elif "qwen" in API_MODEL.lower():
        # vLLM-backed Qwen uses template kwargs; a top-level flag may be ignored.
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    if stop:
        payload["stop"] = stop
    headers = {"Authorization": "Bearer " + API_KEY}
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(120, connect=20)) as client:
            if not stream:
                response = await client.post(API_BASE_URL + "/chat/completions", headers=headers, json=payload)
                response.raise_for_status()
                content = response.json()["choices"][0]["message"].get("content")
                if not isinstance(content, str) or not content.strip():
                    raise ValueError("Empty API answer")
                _api_verified, _api_error = True, None
                yield content
                return
            received = False
            async with client.stream("POST", API_BASE_URL + "/chat/completions", headers=headers, json=payload) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    if not data:
                        continue
                    chunk = json.loads(data)
                    if chunk.get("error"):
                        raise ValueError("API stream error")
                    choices = chunk.get("choices") or []
                    content = choices[0].get("delta", {}).get("content") if choices else None
                    if isinstance(content, str) and content:
                        received = True
                        yield content
            if not received:
                raise ValueError("Empty API stream")
            _api_verified, _api_error = True, None
    except Exception as exc:
        _api_verified = False
        status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
        _api_error = f"API HTTP {status}" if status else f"API {type(exc).__name__}"
        raise LLMUnavailableError(_api_error) from None


def _prepare_cuda_dlls() -> None:
    """CUDA 13 runtime DLLs installed via pip live under site-packages/nvidia;
    llama_cpp loads llama.dll by absolute path with the traditional search mode,
    so the directory must be on PATH (add_dll_directory alone is not enough)."""
    if os.name != "nt":
        return
    try:
        for base in site.getsitepackages():
            for sub in Path(base).glob("nvidia/**/x86_64"):
                if sub.is_dir():
                    os.environ["PATH"] = str(sub) + os.pathsep + os.environ.get("PATH", "")
                    try:
                        os.add_dll_directory(str(sub))
                    except OSError:
                        pass
    except Exception:
        pass


_prepare_cuda_dlls()

llama_cpp: Any = None
_llm: Any = None
_embedder: Any = None
_llm_lock = threading.Lock()
_embed_lock = threading.Lock()
_load_lock = threading.Lock()
_load_error: Optional[str] = None
_warmup_started = False


class LLMUnavailableError(RuntimeError):
    pass


def _load_all() -> None:
    global _llm, _embedder, _load_error, llama_cpp
    # API-only mode must never load a potentially multi-GB local model.
    if LLM_PROVIDER == "api" or (LLM_PROVIDER == "hybrid" and _api_configured() and _api_error is None):
        return
    with _load_lock:
        if _load_error is not None or _llm is not None:
            return
        if LLM_DISABLED:
            _load_error = "LLM_DISABLE=true"
            return
        try:
            from llama_cpp import Llama  # noqa: WPS433
            llama_cpp = True
            if MAIN_GGUF.exists():
                kwargs: Dict[str, Any] = dict(
                    model_path=str(MAIN_GGUF),
                    n_ctx=N_CTX,
                    n_gpu_layers=N_GPU_LAYERS,
                    n_batch=N_BATCH,
                    flash_attn=True,
                    verbose=False,
                )
                if MMPROJ_GGUF.exists():
                    kwargs["mmproj_path"] = str(MMPROJ_GGUF)
                _llm = Llama(**kwargs)
            else:
                _load_error = f"model file missing: {MAIN_GGUF}"
                return
            if EMBED_GGUF.exists():
                _embedder = Llama(
                    model_path=str(EMBED_GGUF),
                    embedding=True,
                    n_ctx=512,
                    n_gpu_layers=N_GPU_LAYERS,
                    verbose=False,
                )
        except Exception as exc:  # pragma: no cover
            _load_error = f"{type(exc).__name__}: {exc}"
            _llm = None
            _embedder = None


def warmup(background: bool = False) -> None:
    """Load models eagerly. Called at app startup."""
    global _warmup_started
    if _warmup_started:
        return
    _warmup_started = True
    if background:
        threading.Thread(target=_load_all, daemon=True).start()
    else:
        _load_all()


def llm_ready() -> bool:
    # Hybrid prefers the online model when configured; local loading is lazy and
    # only needed if the API is absent or fails.
    if LLM_PROVIDER == "api":
        return _api_configured()
    if LLM_PROVIDER == "hybrid" and _api_configured():
        return True
    _load_all()
    return _llm is not None


def llm_status() -> Dict[str, Any]:
    if LLM_PROVIDER == "api":
        return {"provider": "api", "model": API_MODEL, "main_ready": _api_verified,
                "api_configured": _api_configured(), "local_ready": False,
                "embedder_ready": False, "embedding_mode": "hash-demo", "error": _api_error,
                "mock_mode": MOCK_MODE, "data_mode": "mock" if MOCK_MODE else "live-eligible", "n_ctx": None}
    if LLM_PROVIDER == "hybrid" and _api_configured():
        local_ready = _llm is not None
        return {"provider": "hybrid", "model": API_MODEL, "main_ready": _api_verified or local_ready,
                "active_provider": _active_provider if _active_provider in {"api", "local"} else ("api" if _api_verified else ("local" if local_ready else "api-preferred")),
                "api_configured": True, "api_verified": _api_verified,
                "api_error": _api_error, "local_ready": local_ready,
                "local_error": _load_error, "embedder_ready": _embedder is not None,
                "mock_mode": MOCK_MODE, "data_mode": "mock" if MOCK_MODE else "live-eligible", "n_ctx": N_CTX}
    _load_all()
    return {"provider": LLM_PROVIDER, "main_ready": _llm is not None,
            "active_provider": "local" if _llm is not None else "mock-fallback",
            "api_configured": _api_configured(), "api_verified": _api_verified,
            "api_error": _api_error, "local_ready": _llm is not None,
            "embedder_ready": _embedder is not None, "error": _load_error,
            "mock_mode": MOCK_MODE, "data_mode": "mock" if MOCK_MODE else "live-eligible", "n_ctx": N_CTX}


# --------------------------------------------------------------- main model
def _chat_sync(messages: List[Dict[str, str]], temperature: float, max_tokens: int,
               stop: Optional[List[str]] = None) -> str:
    _load_all()
    if _llm is None:
        raise LLMUnavailableError(_load_error or "main model unavailable")
    with _llm_lock:
        out = _llm.create_chat_completion(
            messages=messages, temperature=temperature, max_tokens=max_tokens, stop=stop
        )
    return out["choices"][0]["message"].get("content") or ""


async def chat(messages: List[Dict[str, str]], temperature: float = 0.7,
               max_tokens: int = 1024, stop: Optional[List[str]] = None) -> str:
    global _active_provider
    if LLM_PROVIDER in {"api", "hybrid"} and _api_configured():
        try:
            answer = "".join([part async for part in _api_chat(messages, temperature, max_tokens, stop)])
            _active_provider = "api"
            return answer
        except LLMUnavailableError:
            if LLM_PROVIDER == "api":
                raise
            # Hybrid mode falls back to the local model on API timeout/auth/provider errors.
    if LLM_PROVIDER == "api":
        raise LLMUnavailableError("API configuration missing or LLM disabled")
    loop = asyncio.get_running_loop()
    answer = await loop.run_in_executor(None, _chat_sync, messages, temperature, max_tokens, stop)
    _active_provider = "local"
    return answer


def _chat_stream_sync(messages: List[Dict[str, str]], temperature: float, max_tokens: int,
                      queue: "asyncio.Queue[Optional[Any]]", loop: asyncio.AbstractEventLoop) -> None:
    def put(item: Any) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, item)

    try:
        _load_all()
        if _llm is None:
            put(LLMUnavailableError(_load_error or "main model unavailable"))
            return
        with _llm_lock:
            for chunk in _llm.create_chat_completion(
                messages=messages, temperature=temperature, max_tokens=max_tokens, stream=True
            ):
                delta = chunk["choices"][0].get("delta", {}).get("content")
                if delta:
                    put(delta)
        put(None)
    except Exception as exc:  # propagate to the async side
        put(exc)


async def chat_stream(messages: List[Dict[str, str]], temperature: float = 0.7,
                      max_tokens: int = 1024) -> AsyncIterator[str]:
    """Yield text deltas. Raises LLMUnavailableError inside the stream if the
    model could not be loaded — callers may fall back to mock text."""
    global _active_provider
    if LLM_PROVIDER == "api":
        async for part in _api_chat(messages, temperature, max_tokens, stream=True):
            yield part
        _active_provider = "api"
        return
    if LLM_PROVIDER == "hybrid" and _api_configured():
        # Buffer the online stream before yielding: if the provider fails midway,
        # we can fall back locally without mixing duplicated partial answers.
        try:
            parts = [part async for part in _api_chat(messages, temperature, max_tokens, stream=True)]
            _active_provider = "api"
            for part in parts:
                yield part
            return
        except LLMUnavailableError:
            pass
    loop = asyncio.get_running_loop()
    queue: "asyncio.Queue[Optional[Any]]" = asyncio.Queue()
    loop.run_in_executor(None, _chat_stream_sync, messages, temperature, max_tokens, queue, loop)
    while True:
        item = await queue.get()
        if item is None:
            break
        if isinstance(item, BaseException):
            raise item
        yield item
    _active_provider = "local"


# --------------------------------------------------------------- embedding
def _embed_sync(texts: List[str]) -> List[List[float]]:
    _load_all()
    if _embedder is None:
        raise LLMUnavailableError(_load_error or "embedder unavailable")
    with _embed_lock:
        out = _embedder.create_embedding(input=texts)
    return [item["embedding"] for item in out["data"]]


async def embed(texts: List[str]) -> List[List[float]]:
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, _embed_sync, texts)


def embed_sync(texts: List[str]) -> List[List[float]]:
    return _embed_sync(texts)


# ------------------------------------------------------------------ helpers
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def strip_think(text: str) -> str:
    return _THINK_RE.sub("", text).strip()


def extract_json(text: str) -> Optional[Any]:
    """Extract the first balanced JSON object/array from model output."""
    text = strip_think(text)
    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        if start == -1:
            continue
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == opener:
                depth += 1
            elif ch == closer:
                depth -= 1
                if depth == 0:
                    raw = text[start : i + 1]
                    try:
                        return json.loads(raw)
                    except json.JSONDecodeError:
                        break
        # try next opener type
    # last resort: json fence
    m = re.search(r"```(?:json)?\s*(.+?)```", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            return None
    return None


# ---------------------------------------------------------------- mock LLM
class MockLLM:
    """Deterministic stand-in used when the real model is unavailable, so the
    full pipeline (intent → cards → routes → advice) keeps working."""

    CHAT_REPLIES = [
        "好的，我已了解你的需求。你可以让我帮你规划一份行程（例如「杭州 2 天 1 晚，两人，想吃本地菜」），或对已有安排提问。",
        "收到！如果需要我重新排行程或评估当前安排，直接告诉我即可。",
    ]

    @staticmethod
    def chat(messages: List[Dict[str, str]], temperature: float = 0.7,
             max_tokens: int = 1024) -> str:
        user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        n = sum(ord(c) for c in user)
        return MockLLM.CHAT_REPLIES[n % len(MockLLM.CHAT_REPLIES)]

    @staticmethod
    def chat_stream_tokens(messages: List[Dict[str, str]], temperature: float = 0.7) -> List[str]:
        text = MockLLM.chat(messages, temperature)
        step = 8
        return [text[i : i + step] for i in range(0, len(text), step)]


def is_mock_llm() -> bool:
    if LLM_PROVIDER == "api":
        return not _api_configured()
    if LLM_PROVIDER == "hybrid" and _api_configured():
        return not _api_verified and _llm is None
    _load_all()
    return _llm is None
