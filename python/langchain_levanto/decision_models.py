"""Levanto Sage as a LangChain decision model."""

from __future__ import annotations

import asyncio
import time
import warnings
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import httpx
from langchain_core.decisions import BaseDecisionModel, Box, ClassifierResponse, Question, State
from langchain_core.messages import BaseMessage, convert_to_openai_messages
from langchain_core.utils import from_env, secret_from_env
from pydantic import ConfigDict, Field, JsonValue, SecretStr, field_validator, model_validator
from typing_extensions import Self, override

from langchain_levanto import _decisions
from langchain_levanto._version import DEFAULT_BASE_URL, USER_AGENT

_RETRY_STATUS = {429, 502, 503}
_MEDIA_TYPES = {"image", "image_url", "file", "audio", "video", "input_image", "input_file"}


class LevantoAPIError(Exception):
    """An error response from the Levanto API."""

    def __init__(self, status_code: int, message: str, code: str | None = None) -> None:
        self.status_code = status_code
        self.code = code
        super().__init__(f"Levanto API error {status_code}{f' ({code})' if code else ''}: {message}")


class LevantoDecisionModel(BaseDecisionModel):
    """Levanto Sage: typed answers about text, JSON, chat messages and images.

    Answers `Noul` (yes/no), `Choice` and `Score` questions with full probabilities,
    in about 100–300 ms. Use it directly, or as the `classifier` of LangChain's
    `AutoModeMiddleware` (block risky tool calls) and `ModelRouterMiddleware` (pick a
    model per run).

    The key is read from `LEVANTO_API_KEY` when `api_key` is omitted, and the base URL
    from `LEVANTO_BASE_URL` (default `https://api.levanto.ai`).

    ```python
    from langchain_core.decisions import Choice, Noul
    from langchain_levanto import LevantoDecisionModel

    sage = LevantoDecisionModel()
    response = sage.invoke(
        {
            "state": "I was charged twice. Please refund the duplicate today.",
            "questions": {
                "refund": Noul(instructions="Is the customer asking for money back?"),
                "team": Choice(
                    instructions="Which team should handle this?",
                    criteria={"billing": "Charges and refunds", "technical": "Bugs"},
                ),
            },
        }
    )
    response.nouls["refund"].noul  # 0.997
    response.choices["team"].choice  # "billing"
    ```
    """

    model: str = "sage-latest"
    """`sage-latest` or a pinned Sage model such as `levanto-sage-2`."""

    api_key: SecretStr = Field(default_factory=secret_from_env("LEVANTO_API_KEY", default=""))
    """Levanto API key. Defaults to the `LEVANTO_API_KEY` environment variable."""

    base_url: str = Field(default_factory=from_env("LEVANTO_BASE_URL", default=DEFAULT_BASE_URL))
    """Defaults to the `LEVANTO_BASE_URL` environment variable, then `https://api.levanto.ai`."""

    reasoning: Literal["off", "auto", "on"] | None = None
    """`off` (the API's default), `auto` or `on`. Reasoning answers take several seconds."""

    grounding: dict[str, JsonValue] | None = None
    """Search the web before answering: one config, or `{question_id: config}`."""

    timeout: float | None = Field(default=None, gt=0)
    """Seconds per request. Defaults to 15, or 60 with reasoning `auto` or `on`."""

    max_retries: int = Field(default=2, ge=0)
    """Retries after a connection error, `429`, `502` or `503`."""

    client: httpx.Client | None = Field(default=None, exclude=True, repr=False)
    """Optional `httpx.Client`, used as is and never closed by the model."""

    async_client: httpx.AsyncClient | None = Field(default=None, exclude=True, repr=False)
    """Optional `httpx.AsyncClient`, used as is and never closed by the model."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid", validate_default=True)

    @field_validator("api_key")
    @classmethod
    def _require_key(cls, api_key: SecretStr) -> SecretStr:
        if not api_key.get_secret_value().strip():
            msg = "Levanto API key is required. Pass `api_key` or set `LEVANTO_API_KEY`."
            raise ValueError(msg)
        return api_key

    @model_validator(mode="after")
    def _build_clients(self) -> Self:
        timeout = self.timeout or (60.0 if self.reasoning in ("auto", "on") else 15.0)
        if self.client is None:
            self.client = httpx.Client(timeout=timeout)
        if self.async_client is None:
            self.async_client = httpx.AsyncClient(timeout=timeout)
        return self

    @classmethod
    @override
    def is_lc_serializable(cls) -> bool:
        return True

    @classmethod
    @override
    def get_lc_namespace(cls) -> list[str]:
        return ["langchain_levanto", "decision_models"]

    @property
    @override
    def lc_secrets(self) -> dict[str, str]:
        return {"api_key": "LEVANTO_API_KEY"}

    @property
    @override
    def _provider(self) -> str:
        return "levanto"

    @override
    def _classify(self, state: State, questions: dict[str, Question]) -> ClassifierResponse:
        endpoint, payload = self._request(state, questions)
        assert self.client is not None  # set by _build_clients
        for attempt in range(self.max_retries + 1):
            try:
                response = self.client.post(self._url(endpoint), json=payload, headers=self._headers)
            except (httpx.ConnectError, httpx.RemoteProtocolError, httpx.ReadError):
                if attempt == self.max_retries:
                    raise
                time.sleep(_backoff(attempt))
                continue
            if response.status_code in _RETRY_STATUS and attempt < self.max_retries:
                time.sleep(_backoff(attempt, response))
                continue
            return _parse(response, questions, endpoint)
        raise AssertionError("unreachable")  # pragma: no cover

    @override
    async def _aclassify(self, state: State, questions: dict[str, Question]) -> ClassifierResponse:
        endpoint, payload = self._request(state, questions)
        assert self.async_client is not None  # set by _build_clients
        for attempt in range(self.max_retries + 1):
            try:
                response = await self.async_client.post(self._url(endpoint), json=payload, headers=self._headers)
            except (httpx.ConnectError, httpx.RemoteProtocolError, httpx.ReadError):
                if attempt == self.max_retries:
                    raise
                await asyncio.sleep(_backoff(attempt))
                continue
            if response.status_code in _RETRY_STATUS and attempt < self.max_retries:
                await asyncio.sleep(_backoff(attempt, response))
                continue
            return _parse(response, questions, endpoint)
        raise AssertionError("unreachable")  # pragma: no cover

    def _url(self, endpoint: str) -> str:
        return f"{self.base_url.rstrip('/')}{endpoint}"

    def _request(self, state: State, questions: Mapping[str, Question]) -> tuple[str, dict[str, Any]]:
        """The endpoint and body: images and tool calls go to `/v1/decisions`, the rest to `/v1/systemone`."""
        body = self._payload(state, questions)
        if _has_media(body["state"]):
            if self.grounding is not None:
                msg = "Levanto grounding works on text only, not with images."
                raise ValueError(msg)
            if self.reasoning in ("auto", "on"):
                warnings.warn("Levanto reasoning works on text only: answering without it.", stacklevel=5)
            return "/v1/decisions", _decisions.request_body(self.model, state, questions, image=True)
        if (
            _decisions.has_tool_calls(state)
            and self.reasoning in (None, "off")
            and self.grounding is None
            and _decisions.fits(questions, image=False)
        ):
            return "/v1/decisions", _decisions.request_body(self.model, state, questions, image=False)
        return "/v1/systemone", body

    @property
    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key.get_secret_value()}",
            "Content-Type": "application/json",
            "User-Agent": USER_AGENT,
        }

    def _payload(self, state: State, questions: Mapping[str, Question]) -> dict[str, Any]:
        if not questions:
            msg = "Ask at least one question."
            raise ValueError(msg)
        body_questions: dict[str, Any] = {}
        for qid, question in questions.items():
            if isinstance(question, Box):
                msg = f"Levanto doesn't answer Box questions yet (question {qid!r})."
                raise ValueError(msg)
            body_questions[qid] = question.model_dump(mode="json", exclude_none=True)
        body: dict[str, Any] = {
            "model": self.model,
            "state": serialize_state(state),
            "questions": body_questions,
        }
        options: dict[str, Any] = {}
        if self.reasoning is not None:
            options["reasoning"] = self.reasoning
        if self.grounding is not None:
            options["grounding"] = self.grounding
        if options:
            body["provider"] = {"options": {"levanto": options}}
        return body


def serialize_state(state: State) -> JsonValue:
    """Turn LangChain messages anywhere in the state into `{role, content}` JSON."""
    if state is None or isinstance(state, (bool, int, float)):
        msg = "State must be a string, a JSON object or array, or LangChain messages."
        raise TypeError(msg)
    return _serialize(state)


def _serialize(value: Any) -> JsonValue:
    if isinstance(value, BaseMessage):
        return _serialize(convert_to_openai_messages(value))
    if isinstance(value, Mapping):
        if not all(isinstance(k, str) for k in value):
            msg = "State object keys must be strings."
            raise TypeError(msg)
        return {k: _serialize(v) for k, v in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_serialize(v) for v in value]
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    msg = f"Unsupported state value: {type(value).__name__}."
    raise TypeError(msg)


def _has_media(value: Any) -> bool:
    if isinstance(value, dict):
        if value.get("type") in _MEDIA_TYPES and any(
            k in value for k in ("base64", "url", "data", "file_id", "image_url", "source_type")
        ):
            return True
        return any(_has_media(v) for v in value.values())
    if isinstance(value, list):
        return any(_has_media(v) for v in value)
    return False


def _backoff(attempt: int, response: httpx.Response | None = None) -> float:
    if response is not None:
        retry_after = response.headers.get("retry-after", "")
        try:
            return min(float(retry_after), 10.0)
        except ValueError:
            pass
    return 0.5 * (2**attempt)


def _error(response: httpx.Response) -> LevantoAPIError:
    message, code = response.reason_phrase or "request failed", None
    try:
        data = response.json()
    except ValueError:
        data = None
    if isinstance(data, dict):
        detail = data.get("detail")
        if isinstance(detail, str):
            message = detail
        elif isinstance(detail, list):
            message = "; ".join(str(d.get("msg", d)) if isinstance(d, dict) else str(d) for d in detail)
        elif isinstance(data.get("error"), dict) and isinstance(data["error"].get("message"), str):
            message = data["error"]["message"]
        elif isinstance(data.get("message"), str):
            message = data["message"]
        elif isinstance(data.get("title"), str):
            message = data["title"]
        code = data.get("code") if isinstance(data.get("code"), str) else None
    return LevantoAPIError(response.status_code, message, code)


def _parse(
    response: httpx.Response, questions: Mapping[str, Question], endpoint: str = "/v1/systemone"
) -> ClassifierResponse:
    if response.status_code >= 400:
        raise _error(response)
    data = response.json()
    if endpoint == "/v1/decisions":
        usage = data.get("usage") or {}
        data = {
            **data,
            "answers": _decisions.parse(data, questions),
            "usage": {"input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens")},
        }
    raw_answers = data.get("answers") or {}
    answers: dict[str, Any] = {}
    for qid, question in questions.items():
        raw = raw_answers.get(qid)
        if not isinstance(raw, dict):
            msg = f"Levanto returned no answer for question {qid!r}."
            raise LevantoAPIError(response.status_code, msg)
        answer = dict(raw)
        probs = answer.get("probabilities")
        if answer.get("type") in ("choice", "score") and answer.get("confidence") is None and isinstance(probs, dict):
            # The API leaves confidence out on some answers: use the top probability, as it does.
            answer["confidence"] = max(probs.values(), default=0.0)
        if answer.get("type") == "score" and "legend" not in answer:
            answer["legend"] = dict(enumerate(getattr(question, "criteria", [])))
        answers[qid] = answer
    return ClassifierResponse.model_validate(
        {
            "model": data.get("model") or "sage-latest",
            "answers": answers,
            "usage": data.get("usage"),
            "request_id": response.headers.get("x-request-id"),
        }
    )


__all__ = ["LevantoAPIError", "LevantoDecisionModel", "serialize_state"]
