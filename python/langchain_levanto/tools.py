"""Sage extraction as a LangChain tool."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Literal

import httpx
from langchain_core.callbacks import AsyncCallbackManagerForToolRun, CallbackManagerForToolRun
from langchain_core.tools import BaseTool
from langchain_core.utils import from_env, secret_from_env
from pydantic import BaseModel, ConfigDict, Field, JsonValue, SecretStr, model_validator
from typing_extensions import Self

from langchain_levanto._version import DEFAULT_BASE_URL, USER_AGENT
from langchain_levanto.decision_models import _RETRY_STATUS, _backoff, _error

_FIELDS_HELP = (
    "Field name → what to extract. A field is a description string, "
    '{"type": ..., "definition": ...} with type text, integer, decimal, money, date, time or duration, '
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
        payload = self._payload(content, fields)
        assert self.client is not None  # set by _setup
        for attempt in range(self.max_retries + 1):
            try:
                response = self.client.post(self._endpoint, json=payload, headers=self._headers)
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

    async def aextract(self, content: str, fields: dict[str, JsonValue] | None = None) -> dict[str, Any]:
        """Async `extract`."""
        payload = self._payload(content, fields)
        assert self.async_client is not None  # set by _setup
        for attempt in range(self.max_retries + 1):
            try:
                response = await self.async_client.post(self._endpoint, json=payload, headers=self._headers)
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
        extract = self.fields if self.fields else fields
        if not extract:
            msg = "Say which fields to extract: pass fields, or set them on the tool."
            raise ValueError(msg)
        return {"content": content, "extract": extract}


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


__all__ = ["LevantoExtractTool"]
