"""Requests to `POST /v1/decisions` (OpenAI's Decisions shape), for states with images or tool calls."""

from __future__ import annotations

import json
import warnings
from collections.abc import Mapping, Sequence
from typing import Any

from langchain_core.decisions import Choice, Noul, Question, Score, State
from langchain_core.messages import BaseMessage, convert_to_openai_messages

_IMAGE_TYPES = ("image/png", "image/jpeg", "image/webp")
_MEDIA_TYPES = {"image", "image_url", "file", "audio", "video", "input_image", "input_file", "input_audio"}
MAX_LEVELS = 10
MAX_CHOICES = 255
MAX_CHOICES_WITH_IMAGE = 20


def has_tool_calls(state: Any) -> bool:
    """Whether the state holds an assistant tool call or a tool result."""
    if isinstance(state, BaseMessage):
        return state.type == "tool" or bool(getattr(state, "tool_calls", None))
    if isinstance(state, Mapping):
        return any(has_tool_calls(v) for v in state.values())
    if isinstance(state, Sequence) and not isinstance(state, (str, bytes, bytearray)):
        return any(has_tool_calls(v) for v in state)
    return False


def fits(questions: Mapping[str, Question], *, image: bool) -> bool:
    """Whether `/v1/decisions` takes these questions."""
    for question in questions.values():
        if isinstance(question, Score) and len(question.criteria) > MAX_LEVELS:
            return False
        if isinstance(question, Choice) and len(question.criteria) > (MAX_CHOICES_WITH_IMAGE if image else MAX_CHOICES):
            return False
    return True


def request_body(model: str, state: State, questions: Mapping[str, Question], *, image: bool) -> dict[str, Any]:
    for qid, question in questions.items():
        if isinstance(question, Score) and len(question.criteria) > MAX_LEVELS:
            msg = f"With an image, Levanto score questions take 2 to {MAX_LEVELS} levels (question {qid!r})."
            raise ValueError(msg)
        if isinstance(question, Choice) and image and len(question.criteria) > MAX_CHOICES_WITH_IMAGE:
            msg = f"With an image, Levanto choice questions take 2 to {MAX_CHOICES_WITH_IMAGE} options (question {qid!r})."
            raise ValueError(msg)
    return {
        "model": model,
        "input": _one_image(to_input(state)),
        "questions": [_question(qid, q) for qid, q in questions.items()],
    }


def to_input(state: State) -> list[dict[str, Any]]:
    """The state as conversation items: messages, tool calls and results, other values as user content."""
    items: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []

    def flush() -> None:
        if pending:
            items.append({"role": "user", "content": list(pending)})
            pending.clear()

    def add(value: Any) -> None:
        if isinstance(value, BaseMessage):
            flush()
            items.extend(_message_items(convert_to_openai_messages(value)))
        else:
            pending.extend(_parts(value))

    if isinstance(state, Mapping):
        rest: dict[str, Any] = {}
        for key, value in state.items():
            if isinstance(value, BaseMessage) or _is_messages(value):
                for message in value if _is_messages(value) else [value]:
                    add(message)
            else:
                rest[key] = value
        flush()
        if rest:
            add(rest)
    elif isinstance(state, Sequence) and not isinstance(state, (str, bytes, bytearray)):
        for value in state:
            add(value)
    else:
        add(state)
    flush()
    return items


def parse(data: dict[str, Any], questions: Mapping[str, Question]) -> dict[str, Any]:
    """`/v1/decisions` answers as LangChain answer dicts, keyed by question id."""
    by_name = {a.get("name"): a for a in data.get("answers") or [] if isinstance(a, dict)}
    answers: dict[str, Any] = {}
    for qid, question in questions.items():
        raw = by_name.get(qid)
        if raw is None:
            continue
        probs = raw.get("probabilities") or []
        if raw.get("type") == "predicate":
            answers[qid] = {"type": "noul", "noul": raw["probability"]}
        elif raw.get("type") == "choice":
            answers[qid] = {
                "type": "choice",
                "choice": str(raw["choice"]),
                "confidence": raw.get("confidence"),
                "probabilities": {str(p["value"]): p["probability"] for p in probs},
            }
        elif raw.get("type") == "score":
            answers[qid] = {
                "type": "score",
                "score": raw["score"],
                "confidence": raw.get("confidence"),
                "probabilities": {int(p["value"]): p["probability"] for p in probs},
                "legend": dict(enumerate(getattr(question, "criteria", []))),
            }
    return answers


# --- state ---------------------------------------------------------------------------


def _is_messages(value: Any) -> bool:
    return (
        isinstance(value, Sequence)
        and not isinstance(value, (str, bytes, bytearray))
        and len(value) > 0
        and all(isinstance(v, BaseMessage) for v in value)
    )


def _is_media(value: Any) -> bool:
    return isinstance(value, Mapping) and value.get("type") in _MEDIA_TYPES


def _message_items(message: dict[str, Any]) -> list[dict[str, Any]]:
    role = message.get("role")
    content = message.get("content")
    if role == "tool":
        return [{"type": "function_call_output", "call_id": message.get("tool_call_id", ""), "output": _text(content)}]
    if role == "assistant":
        items: list[dict[str, Any]] = []
        text = _text(content)
        if text.strip():
            # Assistant turns take output_text; input_text is a 400 here.
            items.append({"role": "assistant", "content": [{"type": "output_text", "text": text}]})
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            items.append(
                {
                    "type": "function_call",
                    "call_id": call.get("id", ""),
                    "name": function.get("name", ""),
                    "arguments": function.get("arguments", "{}"),
                }
            )
        return items
    if role in ("system", "developer"):
        # These roles take text only.
        return [{"role": role, "content": [{"type": "input_text", "text": _text(content)}]}]
    parts = _parts(content) if isinstance(content, list) else [{"type": "input_text", "text": _text(content)}]
    return [{"role": "user", "content": parts}]


def _parts(value: Any) -> list[dict[str, Any]]:
    """Content parts for a user message: text, images, and JSON for anything else."""
    if isinstance(value, str):
        return [{"type": "input_text", "text": value}]
    if isinstance(value, list) and all(isinstance(v, Mapping) and "type" in v for v in value):
        out: list[dict[str, Any]] = []
        for block in value:
            out.extend(_parts(block))
        return out
    if _is_media(value):
        return [_image(value)]
    if isinstance(value, Mapping) and value.get("type") == "text" and isinstance(value.get("text"), str):
        return [{"type": "input_text", "text": value["text"]}]
    images: list[dict[str, Any]] = []
    data = _pull_images(value, images)
    if isinstance(data, Mapping) or (isinstance(data, list) and data and all(isinstance(d, Mapping) for d in data)):
        part: dict[str, Any] = {"type": "input_json", "data": data}
    else:
        part = {"type": "input_text", "text": json.dumps(data, ensure_ascii=False)}
    return [part, *images]


def _pull_images(value: Any, images: list[dict[str, Any]]) -> Any:
    """JSON with each media block replaced by "[image]", the images collected in order."""
    if isinstance(value, BaseMessage):
        value = convert_to_openai_messages(value)
    if _is_media(value):
        images.append(_image(value))
        return "[image]"
    if isinstance(value, Mapping):
        return {str(k): _pull_images(v, images) for k, v in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_pull_images(v, images) for v in value]
    return value


def _image(block: Mapping[str, Any]) -> dict[str, Any]:
    """A LangChain media block as an `input_image` with a `data:` URI."""
    url: str | None = None
    if block.get("type") == "image_url":
        inner = block.get("image_url")
        url = inner.get("url") if isinstance(inner, Mapping) else inner
    elif block.get("type") in ("image", "input_image"):
        mime = block.get("mime_type") or "image/png"
        data = block.get("base64") or (block.get("data") if block.get("source_type") == "base64" else None)
        url = f"data:{mime};base64,{data}" if data else block.get("url") or block.get("image_url")
    else:
        msg = f"Levanto decisions read images, not {block.get('type')} content."
        raise ValueError(msg)
    if not isinstance(url, str) or not url.startswith("data:"):
        msg = "Levanto decisions read images sent as base64 data, not URLs."
        raise ValueError(msg)
    mime = url[5:].split(";", 1)[0]
    if mime not in _IMAGE_TYPES:
        msg = f"Levanto decisions read PNG, JPEG or WebP images, not {mime}."
        raise ValueError(msg)
    return {"type": "input_image", "image_url": url}


def _one_image(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sage reads one image per call: keep the last, mark earlier ones as "[image]"."""
    parts = [p for item in items for p in item.get("content") or [] if isinstance(p, dict) and p.get("type") == "input_image"]
    if len(parts) > 1:
        warnings.warn("Levanto reads one image per call: earlier images were left out.", stacklevel=4)
        for part in parts[:-1]:
            part.clear()
            part.update({"type": "input_text", "text": "[image]"})
    return items


def _text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts = [b.get("text", "") for b in content if isinstance(b, Mapping) and b.get("type") == "text"]
        if len(texts) == len(content):
            return "\n".join(texts)
    return json.dumps(content, ensure_ascii=False)


# --- questions -----------------------------------------------------------------------


def _content(value: Any) -> str:
    if isinstance(value, str):
        return value
    images: list[dict[str, Any]] = []
    data = _pull_images(value, images)
    if images:
        msg = "Levanto decisions take images in the state, not in questions."
        raise ValueError(msg)
    return json.dumps(data, ensure_ascii=False)


def _question(qid: str, question: Question) -> dict[str, Any]:
    instructions = _content(question.instructions)
    if isinstance(question, Noul):
        lines = [instructions] if instructions else []
        if question.criteria is not None:
            if question.criteria.true is not None:
                lines.append(f"True when: {_content(question.criteria.true)}")
            if question.criteria.false is not None:
                lines.append(f"False when: {_content(question.criteria.false)}")
        return {"type": "predicate", "name": qid, "instructions": "\n".join(lines)}
    if isinstance(question, Choice):
        choices = [
            {"value": key} if desc is None else {"value": key, "description": _content(desc)}
            for key, desc in question.criteria.items()
        ]
        return {"type": "choice", "name": qid, "instructions": instructions, "choices": choices}
    if isinstance(question, Score):
        levels = [
            {"label": str(i)} if desc is None else {"label": str(i), "description": _content(desc)}
            for i, desc in enumerate(question.criteria)
        ]
        return {"type": "score", "name": qid, "instructions": instructions, "levels": levels}
    msg = f"Levanto doesn't answer {type(question).__name__} questions (question {qid!r})."
    raise ValueError(msg)
