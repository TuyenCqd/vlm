"""Calls to the vLLM OpenAI-compatible server started by serve/start.sh."""

from __future__ import annotations

import json
import urllib.error
import urllib.request


def post_json(url: str, payload: dict, timeout: float, detail_limit: int | None = None) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {detail[:detail_limit]}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"request failed: {exc}") from exc
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"response is not JSON: {raw[:500]}") from exc


def chat_url(base_url: str) -> str:
    return f"{base_url.rstrip('/')}/chat/completions"


def video_chat(model: str, system: str, video_url: str, max_tokens: int) -> dict:
    """One clip, temperature 0: the request every scorer sends."""
    return {
        "model": model,
        "temperature": 0,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": [{"type": "video_url", "video_url": {"url": video_url}}]},
        ],
    }


def first_choice(body: dict) -> dict:
    return (body.get("choices") or [{}])[0]


def first_content(body: dict):
    return (first_choice(body).get("message") or {}).get("content")
