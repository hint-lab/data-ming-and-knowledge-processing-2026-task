"""Shared JSON completion transport for OpenAI-compatible Chat Completions."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import json
import os
from urllib.parse import urlsplit, urlunsplit

import requests


DEEPSEEK_URL = "https://api.deepseek.com/chat/completions"
DEFAULT_MODEL = "deepseek-flash"
_session_config = ContextVar("openpick_model_config", default=None)


class DeepSeekError(Exception):
    """A failure code without provider response text or request data."""


@dataclass(frozen=True)
class Completion:
    content: str
    model: str
    finish_reason: str | None
    requested_model: str


@dataclass(frozen=True)
class ModelConfig:
    endpoint: str
    model: str
    api_key: str = ""
    deepseek_options: bool = False


def custom_config(address, model, api_key):
    try:
        url = urlsplit(address.strip())
        url.port
    except ValueError:
        raise ValueError("请输入有效的 API 地址。") from None
    if (url.scheme not in {"http", "https"} or not url.hostname
            or url.username is not None or url.password is not None or url.query or url.fragment):
        raise ValueError("请输入 HTTP 或 HTTPS API 地址。地址中请勿带账号、查询参数或片段。")
    if not model.strip():
        raise ValueError("请输入服务商提供的模型 ID。")
    path = url.path.rstrip("/")
    if not path.endswith("/chat/completions"):
        path += "/chat/completions"
    return ModelConfig(urlunsplit(url._replace(path=path)), model.strip(), api_key.strip())


@contextmanager
def session_credentials(config):
    token = _session_config.set(config)
    try:
        yield
    finally:
        _session_config.reset(token)


def _config():
    if config := _session_config.get():
        return config
    if key := os.environ.get("DEEPSEEK_API_KEY", "").strip():
        return ModelConfig(DEEPSEEK_URL, os.environ.get("DEEPSEEK_MODEL", "").strip() or DEFAULT_MODEL,
                           key, deepseek_options=True)
    return None


def is_configured():
    return _config() is not None


def complete_json(prompt, inputs, *, max_tokens, read_timeout=55):
    config = _config()
    if config is None:
        raise DeepSeekError("configuration")
    model = config.model
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps(inputs, ensure_ascii=False)},
        ],
        "stream": False,
    }
    if config.deepseek_options:
        body.update(response_format={"type": "json_object"}, thinking={"type": "disabled"},
                    max_tokens=max_tokens)
    headers = {"Authorization": f"Bearer {config.api_key}"} if config.api_key else {}
    try:
        response = requests.post(
            config.endpoint,
            headers=headers,
            json=body,
            timeout=(5, read_timeout),
            allow_redirects=False,
        )
    except requests.Timeout:
        raise DeepSeekError("timeout") from None
    except requests.RequestException:
        raise DeepSeekError("connection") from None
    if response.status_code != 200:
        raise DeepSeekError({401: "authentication", 402: "balance", 429: "rate_limit"}.get(
            response.status_code, "provider"))
    try:
        payload = response.json()
        choice = payload["choices"][0]
        content = choice["message"]["content"]
        if not isinstance(content, str):
            raise ValueError
        reported_model = payload.get("model")
        if not isinstance(reported_model, str) or not reported_model.strip() or len(reported_model) > 120:
            reported_model = ""
        return Completion(content, reported_model, choice.get("finish_reason"), model)
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        raise DeepSeekError("response") from None
