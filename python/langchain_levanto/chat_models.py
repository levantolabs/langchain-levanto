"""Levanto's LLMs as a LangChain chat model."""

from __future__ import annotations

import os
from typing import Any, Literal

from langchain_core.language_models import LangSmithParams
from langchain_openai import ChatOpenAI
from pydantic import Field, model_validator
from typing_extensions import override

from langchain_levanto._version import DEFAULT_BASE_URL, USER_AGENT

Target = Literal["economy", "balanced", "quality"]


class ChatLevanto(ChatOpenAI):
    """Levanto's LLMs, through the OpenAI-compatible API at `api.levanto.ai/v1`.

    `model="auto"` (the default) lets the router pick a model per request. Any id from
    `GET /v1/models`, such as `"deepseek/deepseek-v4-flash"`, pins one model. The model
    that answered is in `response.response_metadata["model_name"]`.

    The key is read from `LEVANTO_API_KEY` when `api_key` is omitted, and the base URL
    from `LEVANTO_BASE_URL` (default `https://api.levanto.ai`). `OPENAI_API_KEY` and
    `OPENAI_BASE_URL` are never used.

    ```python
    from langchain_levanto import ChatLevanto

    llm = ChatLevanto(target="economy")
    llm.invoke("Summarize this ticket in one sentence: ...")
    ```
    """

    model_name: str = Field(default="auto", alias="model")
    """`auto` for the router, or a model id from `GET /v1/models`."""

    target: Target | None = None
    """The router's spending target. Without it, the key's router setting applies."""

    routing: dict[str, Any] | None = None
    """Finer router settings, such as `{"cost_quality_tradeoff": 0}` (0 = best quality,
    10 = cheapest)."""

    @model_validator(mode="before")
    @classmethod
    def _levanto_defaults(cls, values: Any) -> Any:
        if not isinstance(values, dict):
            return values
        values = dict(values)
        # Accept both the alias and the field name, and never fall back to OPENAI_API_KEY.
        if "openai_api_key" in values:
            values.setdefault("api_key", values.pop("openai_api_key"))
        if values.get("api_key") is None:
            key = os.environ.get("LEVANTO_API_KEY", "").strip()
            if not key:
                msg = "Levanto API key is required. Pass `api_key` or set `LEVANTO_API_KEY`."
                raise ValueError(msg)
            values["api_key"] = key

        if "openai_api_base" in values:
            values.setdefault("base_url", values.pop("openai_api_base"))
        base = values.get("base_url") or os.environ.get("LEVANTO_BASE_URL", "").strip() or DEFAULT_BASE_URL
        values["base_url"] = _v1(base)

        values.setdefault("stream_usage", True)
        values.setdefault("use_responses_api", False)
        headers = dict(values.get("default_headers") or {})
        headers.setdefault("User-Agent", USER_AGENT)
        values["default_headers"] = headers

        extra = dict(values.get("extra_body") or {})
        if values.get("target") is not None:
            extra["target"] = values["target"]
        if values.get("routing") is not None:
            extra["routing"] = values["routing"]
        if extra:
            values["extra_body"] = extra
        return values

    @property
    @override
    def _llm_type(self) -> str:
        return "levanto-chat"

    @property
    @override
    def lc_secrets(self) -> dict[str, str]:
        return {"openai_api_key": "LEVANTO_API_KEY"}

    @classmethod
    @override
    def get_lc_namespace(cls) -> list[str]:
        return ["langchain_levanto", "chat_models"]

    @override
    def _get_ls_params(self, stop: list[str] | None = None, **kwargs: Any) -> LangSmithParams:
        params = super()._get_ls_params(stop=stop, **kwargs)
        params["ls_provider"] = "levanto"
        return params


def _v1(base: str) -> str:
    base = base.rstrip("/")
    return base if base.endswith("/v1") else f"{base}/v1"


__all__ = ["ChatLevanto"]
