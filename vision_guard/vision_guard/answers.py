"""Read the JSON object out of a model reply."""

from __future__ import annotations

import json


def _strip_fence(text: str) -> str:
    body = text.strip()
    if body.startswith("```"):
        body = body.split("\n", 1)[-1]
        if body.endswith("```"):
            body = body[: body.rfind("```")]
        body = body.strip()
    return body


def _json_span(body: str) -> str | None:
    start = body.find("{")
    end = body.rfind("}")
    if start < 0 or end < start:
        return None
    return body[start : end + 1]


def parse_violation(text: str) -> tuple[bool | None, str | None]:
    """(violation, None) or (None, reason). A reply that is not JSON counts as no answer."""
    span = _json_span(_strip_fence(text))
    if span is None:
        return None, "no json object"
    try:
        parsed = json.loads(span)
    except json.JSONDecodeError as exc:
        return None, f"invalid json ({exc})"
    if not isinstance(parsed, dict) or not isinstance(parsed.get("violation"), bool):
        return None, "missing boolean violation"
    return parsed["violation"], None


def parse_answer(text: str) -> tuple[dict | None, str | None]:
    """(object, None) or (None, reason), without requiring a violation flag."""
    span = _json_span(_strip_fence(text))
    if span is None:
        return None, "no json object"
    try:
        parsed = json.loads(span)
    except json.JSONDecodeError as exc:
        return None, f"invalid json ({exc})"
    if not isinstance(parsed, dict):
        return None, "json is not an object"
    return parsed, None


def extract_json(text: str) -> dict | None:
    span = _json_span(text)
    if span is None:
        return None
    try:
        body = json.loads(span)
    except json.JSONDecodeError:
        return None
    return body if isinstance(body, dict) else None


def parse_answer_text(text: str) -> dict | None:
    """Object typed into the review box, with or without a ```json fence."""
    raw = str(text or "").strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        if raw.lower().startswith("json"):
            raw = raw[4:].strip()
    return extract_json(raw)


def answer_truth(answer: str, where: str) -> bool:
    """The violation flag of a stored assistant answer. Anything else is a data error."""
    span = _json_span(answer)
    if span is None:
        raise ValueError(f"{where}: assistant answer has no JSON object")
    try:
        parsed = json.loads(span)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{where}: assistant answer is not JSON ({exc})") from exc
    if not isinstance(parsed, dict) or not isinstance(parsed.get("violation"), bool):
        raise ValueError(f"{where}: assistant answer has no boolean violation")
    return parsed["violation"]


def violation_flag(answer: str) -> str:
    """"true", "false" or "other", read from the raw text for build summaries."""
    if '"violation": true' in answer or '"violation":true' in answer:
        return "true"
    if '"violation": false' in answer or '"violation":false' in answer:
        return "false"
    return "other"


def punches_summary(reply: dict | None) -> str:
    if reply is None:
        return "unparsed"
    items = reply.get("punches") or []
    if not items:
        return "no punch"
    return ", ".join(
        f"{'in' if item.get('enter') else 'PHANTOM'} {item.get('t')}s {item.get('gap')}" for item in items
    )


def as_bool(value) -> bool | None:
    if isinstance(value, bool):
        return value
    flag = str(value).strip().lower()
    if flag in {"true", "yes"}:
        return True
    if flag in {"false", "no"}:
        return False
    return None
