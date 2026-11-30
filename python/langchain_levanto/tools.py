"""Sage extraction as a LangChain tool."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import httpx
from langchain_core.callbacks import AsyncCallbackManagerForToolRun, CallbackManagerForToolRun
from langchain_core.tools import BaseTool
from langchain_core.utils import from_env, secret_from_env
from pydantic import BaseModel, ConfigDict, Field, JsonValue, SecretStr, model_validator
from typing_extensions import Self

from langchain_levanto import _http
from langchain_levanto._version import DEFAULT_BASE_URL, USER_AGENT
from langchain_levanto.decision_models import _RETRY_STATUS, _backoff, _error

_FIELDS_HELP = (
    "Field name → what to extract. A field is a description string, "
    '{"type": ..., "definition": ...} with type text, integer, decimal, money, date, time, datetime or duration, '
    'or a one-item list for every mention, e.g. ["a product billed"].'
)


class _ContentInput(BaseModel):
    content: str = Field(description="The document text.")


class _ContentAndFieldsInput(BaseModel):
    content: str = Field(description="The document text.")
    fields: dict[str, JsonValue] = Field(description=_FIELDS_HELP)


class LevantoExtractTool(BaseTool):
    """Levanto Sage extraction: typed values out of a document.

    Give it `fields` to fix what it extracts (the agent then passes only the document),
    or leave them out and let the agent choose the fields on each call. Values the
    document doesn't state, or that Sage isn't sure of, come back as `None`.

    ```python
    from langchain_levanto import LevantoExtractTool

    invoices = LevantoExtractTool(
        fields={
            "vendor": "the company issuing the invoice",
            "total": {"type": "money"},
            "due_date": {"type": "date"},
            "products": ["a product or service billed"],
        }
    )
    invoices.extract(invoice_text)["values"]
    # {"vendor": "Nordlicht GmbH", "total": {"amount": 540.0, "currency": "EUR"}, ...}
    invoices.extract_batch([first_text, second_text])["results"][1]["values"]

    agent = create_agent(model, tools=[invoices])
    ```

    In an agent, the tool returns the values and, per field, the source text and
    probability. The full API response is the tool message's `artifact`.
    """

    name: str = "levanto_extract"
    description: str = ""
    fields: dict[str, JsonValue] | None = None
    """What to extract, fixed for every call. Leave out to let the agent choose."""

    api_key: SecretStr = Field(default_factory=secret_from_env("LEVANTO_API_KEY", default=""))
    """Levanto API key. Defaults to the `LEVANTO_API_KEY` environment variable."""

    base_url: str = Field(default_factory=from_env("LEVANTO_BASE_URL", default=DEFAULT_BASE_URL))
    """Defaults to the `LEVANTO_BASE_URL` environment variable, then `https://api.levanto.ai`."""

    timeout: float = Field(default=30.0, gt=0)
    """Seconds per request."""

    max_retries: int = Field(default=2, ge=0)
    """Retries after a connection error, `429`, `502` or `503`."""

    client: httpx.Client | None = Field(default=None, exclude=True, repr=False)
    async_client: httpx.AsyncClient | None = Field(default=None, exclude=True, repr=False)

    response_format: Literal["content", "content_and_artifact"] = "content_and_artifact"

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @model_validator(mode="after")
    def _setup(self) -> Self:
        if not self.api_key.get_secret_value().strip():
            msg = "Levanto API key is required. Pass `api_key` or set `LEVANTO_API_KEY`."
            raise ValueError(msg)
        if self.fields is not None and not self.fields:
            msg = "fields must name at least one field."
            raise ValueError(msg)
        if self.args_schema is None:
            self.args_schema = _ContentInput if self.fields else _ContentAndFieldsInput
        if not self.description:
            if self.fields:
                self.description = (
                    f"Extract {', '.join(self.fields)} from a document's text. "
                    "A value is null when the document doesn't state it."
                )
            else:
                self.description = (
                    "Extract typed values from a document's text. A value is null when the "
                    "document doesn't state it. Values come only from what the text states: "
                    "extract the parts and compute in code."
                )
        if self.client is None:
            self.client = httpx.Client(timeout=self.timeout)
        if self.async_client is None:
            self.async_client = httpx.AsyncClient(timeout=self.timeout)
        return self

    def extract(self, content: str, fields: dict[str, JsonValue] | None = None) -> dict[str, Any]:
        """Call `POST /v1/extract` and return its response: `values`, `results` and `meta`."""
        return self._post(self._endpoint, self._payload(content, fields))

    async def aextract(self, content: str, fields: dict[str, JsonValue] | None = None) -> dict[str, Any]:
        """Async `extract`."""
        return await self._apost(self._endpoint, self._payload(content, fields))

    def extract_batch(self, contents: list[str], fields: dict[str, JsonValue] | None = None) -> dict[str, Any]:
        """Call `POST /v1/extract/batch`: the same fields from up to 64 documents in one request.

        Returns `results`, one item per document in order (`ok`, then `values` and `results`, or `error`),
        and `meta`.
        """
        return self._post(self._batch_endpoint, self._batch_payload(contents, fields))

    async def aextract_batch(self, contents: list[str], fields: dict[str, JsonValue] | None = None) -> dict[str, Any]:
        """Async `extract_batch`."""
        return await self._apost(self._batch_endpoint, self._batch_payload(contents, fields))

    def _post(self, url: str, payload: dict[str, Any]) -> dict[str, Any]:
        assert self.client is not None  # set by _setup
        for attempt in range(self.max_retries + 1):
            try:
                response = self.client.post(url, json=payload, headers=self._headers)
            except (httpx.ConnectError, httpx.RemoteProtocolError, httpx.ReadError):
                if attempt == self.max_retries:
                    raise
                time.sleep(_backoff(attempt))
                continue
            if response.status_code in _RETRY_STATUS and attempt < self.max_retries:
                time.sleep(_backoff(attempt, response))
                continue
            if response.status_code >= 400:
                raise _error(response)
            return response.json()
        raise AssertionError("unreachable")  # pragma: no cover

    async def _apost(self, url: str, payload: dict[str, Any]) -> dict[str, Any]:
        assert self.async_client is not None  # set by _setup
        for attempt in range(self.max_retries + 1):
            try:
                response = await self.async_client.post(url, json=payload, headers=self._headers)
            except (httpx.ConnectError, httpx.RemoteProtocolError, httpx.ReadError):
                if attempt == self.max_retries:
                    raise
                await asyncio.sleep(_backoff(attempt))
                continue
            if response.status_code in _RETRY_STATUS and attempt < self.max_retries:
                await asyncio.sleep(_backoff(attempt, response))
                continue
            if response.status_code >= 400:
                raise _error(response)
            return response.json()
        raise AssertionError("unreachable")  # pragma: no cover

    def _run(
        self,
        content: str,
        fields: dict[str, JsonValue] | None = None,
        run_manager: CallbackManagerForToolRun | None = None,
    ) -> tuple[str, dict[str, Any]]:
        data = self.extract(content, fields)
        return json.dumps(summarize(data), ensure_ascii=False), data

    async def _arun(
        self,
        content: str,
        fields: dict[str, JsonValue] | None = None,
        run_manager: AsyncCallbackManagerForToolRun | None = None,
    ) -> tuple[str, dict[str, Any]]:
        data = await self.aextract(content, fields)
        return json.dumps(summarize(data), ensure_ascii=False), data

    @property
    def _endpoint(self) -> str:
        return f"{self.base_url.rstrip('/')}/v1/extract"

    @property
    def _batch_endpoint(self) -> str:
        return f"{self._endpoint}/batch"

    @property
    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key.get_secret_value()}",
            "Content-Type": "application/json",
            "User-Agent": USER_AGENT,
        }

    def _payload(self, content: str, fields: dict[str, JsonValue] | None) -> dict[str, Any]:
        if not isinstance(content, str) or not content.strip():
            msg = "content must be the document's text."
            raise ValueError(msg)
        return {"content": content, "extract": self._fields(fields)}

    def _batch_payload(self, contents: list[str], fields: dict[str, JsonValue] | None) -> dict[str, Any]:
        if isinstance(contents, str) or not isinstance(contents, (list, tuple)) or not 1 <= len(contents) <= 64:
            msg = "contents must be a list of 1 to 64 documents."
            raise ValueError(msg)
        if any(not isinstance(c, str) or not c.strip() for c in contents):
            msg = "Each of contents must be a document's text."
            raise ValueError(msg)
        return {"contents": list(contents), "extract": self._fields(fields)}

    def _fields(self, fields: dict[str, JsonValue] | None) -> dict[str, JsonValue]:
        extract = self.fields if self.fields else fields
        if not extract:
            msg = "Say which fields to extract: pass fields, or set them on the tool."
            raise ValueError(msg)
        return extract


def summarize(data: dict[str, Any]) -> dict[str, Any]:
    """The values, plus each field's source text and probability (lists: one per mention)."""

    def evidence(result: Any) -> Any:
        if not isinstance(result, dict) or result.get("value") is None:
            return None
        return {"text": result.get("text"), "probability": result.get("probability")}

    sources: dict[str, Any] = {}
    for name, result in (data.get("results") or {}).items():
        if isinstance(result, dict) and isinstance(result.get("values"), list):
            sources[name] = [evidence(r) for r in result["values"]]
        else:
            sources[name] = evidence(result)
    return {"values": data.get("values") or {}, "sources": sources}


class _DecideInput(BaseModel):
    kind: Literal["yesno", "choice", "scale", "tags", "sort"] = Field(
        description="yesno: a probability. choice: one of `options`. scale: a level from `levels`. "
        "tags: which of `tags` apply. sort: `items` in the order asked."
    )
    instructions: str = Field(description="The question, or for sort the order wanted (e.g. 'most urgent first').")
    content: str | None = Field(default=None, description="The text to judge. Not used by sort.")
    options: list[str] | None = Field(default=None, description="choice: 2 to 256 options.")
    levels: list[str] | None = Field(default=None, description="scale: 2 to 26 levels, lowest first.")
    tags: list[str] | None = Field(default=None, description="tags: 1 to 120 tags.")
    items: list[str] | None = Field(default=None, description="sort: 2 to 120 items.")


class LevantoDecideTool(BaseTool):
    """Levanto Sage as an agent tool: yes/no, choice, scale, tags and sort.

    ```python
    from langchain_levanto import LevantoDecideTool

    decide = LevantoDecideTool()
    decide.invoke({"kind": "tags", "instructions": "Which topics does it raise?",
                   "content": "I was charged twice and the app crashes.", "tags": ["billing", "bug", "shipping"]})
    # '{"tags": {"billing": 1.0, "bug": 1.0, "shipping": 0.0}}'

    decide.decide_batch([
        {"content": ticket, "questions": [{"kind": "yesno", "id": "refund", "instructions": "Asking for money back?"}]},
        {"items": ["Typo on the pricing page", "Database down"], "questions": [{"kind": "sort", "instructions": "Most urgent first"}]},
    ])["results"][0]["answers"][0]["result"]["result"]
    # {"answer": "yes", "probability": 0.98}

    agent = create_agent(model, tools=[decide])
    ```

    The tool returns the answer as JSON; the full API response is the tool message's `artifact`.
    """

    name: str = "levanto_decide"
    description: str = (
        "Answer a question about a text with a typed result: yes/no with a probability, one of a few "
        "options, a level on a scale, which tags apply, or a list sorted as asked."
    )
    args_schema: type[BaseModel] = _DecideInput

    model: str = "sage-latest"
    api_key: SecretStr = Field(default_factory=secret_from_env("LEVANTO_API_KEY", default=""))
    """Levanto API key. Defaults to the `LEVANTO_API_KEY` environment variable."""

    base_url: str = Field(default_factory=from_env("LEVANTO_BASE_URL", default=DEFAULT_BASE_URL))
    """Defaults to the `LEVANTO_BASE_URL` environment variable, then `https://api.levanto.ai`."""

    timeout: float = Field(default=30.0, gt=0)
    max_retries: int = Field(default=2, ge=0)
    client: httpx.Client | None = Field(default=None, exclude=True, repr=False)
    async_client: httpx.AsyncClient | None = Field(default=None, exclude=True, repr=False)

    response_format: Literal["content", "content_and_artifact"] = "content_and_artifact"

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @model_validator(mode="after")
    def _setup(self) -> Self:
        if not self.api_key.get_secret_value().strip():
            msg = "Levanto API key is required. Pass `api_key` or set `LEVANTO_API_KEY`."
            raise ValueError(msg)
        if self.client is None:
            self.client = httpx.Client(timeout=self.timeout)
        if self.async_client is None:
            self.async_client = httpx.AsyncClient(timeout=self.timeout)
        return self

    def _run(self, run_manager: CallbackManagerForToolRun | None = None, **args: Any) -> tuple[str, dict[str, Any]]:
        request = _DecideInput(**args)
        assert self.client is not None  # set by _setup
        data = _http.post(self.client, self._url, decide_payload(request), self.api_key, self.max_retries)
        return json.dumps(decide_answer(request, data), ensure_ascii=False), data

    async def _arun(
        self, run_manager: AsyncCallbackManagerForToolRun | None = None, **args: Any
    ) -> tuple[str, dict[str, Any]]:
        request = _DecideInput(**args)
        assert self.async_client is not None  # set by _setup
        data = await _http.apost(self.async_client, self._url, decide_payload(request), self.api_key, self.max_retries)
        return json.dumps(decide_answer(request, data), ensure_ascii=False), data

    def decide_batch(
        self, requests: Sequence[Mapping[str, Any]], reasoning: Literal["off", "auto", "on"] | None = None
    ) -> dict[str, Any]:
        """Call `POST /decide/batch`: many decisions in one request.

        Each item of `requests` is a group: `content` (text), `image` (a PNG, JPEG or WebP `data:` URI,
        with optional `content` text) or, for sort, the `items` to order; and its `questions`. A question
        takes the tool's fields (`kind`, `instructions`, `options`, `levels`, `tags`) plus an optional `id`
        (default `q1`, `q2`, ...) and, except for sort and images, `grounding`. A group's content counts
        once for all its questions.

        Returns `results`, one per group in order, each with `answers` in question order (`ok`, then
        `result` or `error`), and `meta`. Sort answers list item positions as strings (`"0"` is the first).
        """
        assert self.client is not None  # set by _setup
        return _http.post(
            self.client, self._batch_url, decide_batch_payload(requests, reasoning), self.api_key, self.max_retries
        )

    async def adecide_batch(
        self, requests: Sequence[Mapping[str, Any]], reasoning: Literal["off", "auto", "on"] | None = None
    ) -> dict[str, Any]:
        """Async `decide_batch`."""
        assert self.async_client is not None  # set by _setup
        payload = decide_batch_payload(requests, reasoning)
        return await _http.apost(self.async_client, self._batch_url, payload, self.api_key, self.max_retries)

    @property
    def _url(self) -> str:
        return f"{self.base_url.rstrip('/')}/decide"

    @property
    def _batch_url(self) -> str:
        return f"{self._url}/batch"


def _need(values: list[str] | None, name: str, kind: str) -> list[str]:
    if not values:
        msg = f"A {kind} question needs `{name}`."
        raise ValueError(msg)
    return values


def _question(r: _DecideInput | _BatchQuestion, qid: str) -> dict[str, Any]:
    question: dict[str, Any] = {"kind": r.kind, "id": qid}
    if r.instructions is not None:
        question["instructions"] = r.instructions
    if r.kind == "choice":
        question["options"] = [{"option": o} for o in _need(r.options, "options", r.kind)]
    elif r.kind == "scale":
        question["levels"] = [{"level": i, "description": d} for i, d in enumerate(_need(r.levels, "levels", r.kind))]
    elif r.kind == "tags":
        question["tags"] = [{"id": t} for t in _need(r.tags, "tags", r.kind)]
    return question


def _list(items: list[str]) -> dict[str, Any]:
    return {"kind": "list", "value": [{"id": str(i), "content": item} for i, item in enumerate(items)]}


def decide_payload(r: _DecideInput) -> dict[str, Any]:
    """The `POST /decide` body for one tool call."""
    if r.kind == "sort":
        content: Any = _list(_need(r.items, "items", r.kind))
    else:
        if not r.content:
            msg = f"A {r.kind} question needs `content`."
            raise ValueError(msg)
        content = r.content
    return {"content": content, "question": _question(r, r.kind)}


class _BatchQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["yesno", "choice", "scale", "tags", "sort"]
    id: str | None = None
    instructions: str | None = None
    options: list[str] | None = None
    levels: list[str] | None = None
    tags: list[str] | None = None
    grounding: dict[str, JsonValue] | None = None


class _BatchGroup(BaseModel):
    model_config = ConfigDict(extra="forbid")

    content: str | None = None
    image: str | None = None
    items: list[str] | None = None
    questions: list[_BatchQuestion] = Field(min_length=1)


_IMAGE_URIS = ("data:image/png;base64,", "data:image/jpeg;base64,", "data:image/webp;base64,")
MAX_CHOICES_WITH_IMAGE = 20


def decide_batch_payload(
    requests: Sequence[Mapping[str, Any]], reasoning: Literal["off", "auto", "on"] | None = None
) -> dict[str, Any]:
    """The `POST /decide/batch` body: one group per item of `requests`."""
    if isinstance(requests, (str, Mapping)) or not isinstance(requests, Sequence) or not requests:
        msg = "requests must be a list of groups, each with its content and questions."
        raise ValueError(msg)
    if reasoning not in (None, "off", "auto", "on"):
        msg = "reasoning must be off, auto or on."
        raise ValueError(msg)
    body: dict[str, Any] = {"requests": [_group(_BatchGroup.model_validate(g), i) for i, g in enumerate(requests)]}
    if reasoning is not None:
        body["reasoning"] = reasoning
    return body


def _group(g: _BatchGroup, i: int) -> dict[str, Any]:
    at = f"requests[{i}]"
    sort = sum(q.kind == "sort" for q in g.questions)
    if sort:
        if sort < len(g.questions):
            msg = f"{at}: a sort group takes only sort questions; put the others in their own group."
            raise ValueError(msg)
        if g.content is not None or g.image is not None:
            msg = f"{at}: sort orders `items`; put any context in the instructions, not in content or image."
            raise ValueError(msg)
        content: Any = _list(_need(g.items, "items", "sort"))
    else:
        if g.items is not None:
            msg = f"{at}: `items` are for sort questions; give `content` or `image` for the others."
            raise ValueError(msg)
        if g.image is not None:
            if not g.image.startswith(_IMAGE_URIS):
                msg = f"{at}: `image` must be a PNG, JPEG or WebP `data:` URI (base64)."
                raise ValueError(msg)
            content = {"kind": "image", "media": g.image}
            if g.content:
                content["text"] = g.content
        elif g.content and g.content.strip():
            content = g.content
        else:
            msg = f"{at}: give the text as `content`, or an `image`."
            raise ValueError(msg)
    questions: list[dict[str, Any]] = []
    for j, q in enumerate(g.questions):
        where = f"{at}.questions[{j}]"
        qid = q.id if q.id and q.id.strip() else f"q{j + 1}"
        if any(seen["id"] == qid for seen in questions):
            msg = f"{where}: id {qid!r} is used twice in this group."
            raise ValueError(msg)
        if q.kind != "tags" and not (q.instructions or "").strip():
            msg = f"{where}: a {q.kind} question needs `instructions`."
            raise ValueError(msg)
        if g.image is not None and q.kind == "choice" and len(q.options or []) > MAX_CHOICES_WITH_IMAGE:
            msg = f"{where}: with an image, choice takes up to {MAX_CHOICES_WITH_IMAGE} options."
            raise ValueError(msg)
        question = _question(q, qid)
        if q.grounding is not None:
            if q.kind == "sort" or g.image is not None:
                msg = f"{where}: `grounding` doesn't work with sort or images."
                raise ValueError(msg)
            question["grounding"] = q.grounding
        questions.append(question)
    return {"content": content, "questions": questions}


def decide_answer(r: _DecideInput, data: dict[str, Any]) -> dict[str, Any]:
    """The answer in the words of the request."""
    result = data.get("result") or {}
    if r.kind == "yesno":
        return {"answer": result.get("answer"), "probability": result.get("probability")}
    if r.kind == "choice":
        return {"choice": result.get("chosen"), "probability": result.get("probability")}
    if r.kind == "scale":
        levels = r.levels or []
        expectation = result.get("expectation")
        level = levels[round(expectation)] if isinstance(expectation, (int, float)) and levels else None
        return {"level": level, "score": expectation, "confidence": result.get("confidence")}
    if r.kind == "tags":
        return {"tags": {t.get("id"): round(t.get("probability", 0.0), 4) for t in result.get("tags") or []}}
    items = r.items or []
    order = [int(i) for i in result.get("sorted") or [] if str(i).isdigit() and int(i) < len(items)]
    return {"sorted": [items[i] for i in order], "confidence": result.get("confidence")}


__all__ = ["LevantoDecideTool", "LevantoExtractTool"]
