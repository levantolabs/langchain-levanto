"""Sage sort as a LangChain document compressor (reranker)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import httpx
from langchain_core.callbacks import Callbacks
from langchain_core.documents import BaseDocumentCompressor, Document
from langchain_core.utils import from_env, secret_from_env
from pydantic import ConfigDict, Field, SecretStr, model_validator
from typing_extensions import Self, override

from langchain_levanto import _http
from langchain_levanto._version import DEFAULT_BASE_URL

MAX_DOCUMENTS = 120


class LevantoReranker(BaseDocumentCompressor):
    """Reorder documents by relevance to the query with Sage sort.

    Keeps the `top_n` most relevant, each with `metadata["rank"]` (1 is the most
    relevant). Sorts 2 to 120 documents per call.

    ```python
    from langchain_levanto import LevantoReranker

    best = LevantoReranker(top_n=3).compress_documents(docs, "What is the capital of France?")
    ```

    Use it as the `base_compressor` of a `ContextualCompressionRetriever` to rerank
    what a retriever returns.
    """

    top_n: int | None = Field(default=3, ge=1)
    """How many documents to keep. `None` keeps them all, reordered."""

    instructions: str = "Most relevant to this query first: {query}"
    """The order wanted; `{query}` is replaced by the query."""

    model: str = "sage-latest"
    api_key: SecretStr = Field(default_factory=secret_from_env("LEVANTO_API_KEY", default=""))
    """Levanto API key. Defaults to the `LEVANTO_API_KEY` environment variable."""

    base_url: str = Field(default_factory=from_env("LEVANTO_BASE_URL", default=DEFAULT_BASE_URL))
    """Defaults to the `LEVANTO_BASE_URL` environment variable, then `https://api.levanto.ai`."""

    timeout: float = Field(default=30.0, gt=0)
    max_retries: int = Field(default=2, ge=0)
    client: httpx.Client | None = Field(default=None, exclude=True, repr=False)
    async_client: httpx.AsyncClient | None = Field(default=None, exclude=True, repr=False)

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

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

    @override
    def compress_documents(
        self, documents: Sequence[Document], query: str, callbacks: Callbacks | None = None
    ) -> Sequence[Document]:
        if len(documents) < 2:
            return self._ranked(documents, list(range(len(documents))))
        assert self.client is not None  # set by _setup
        data = _http.post(self.client, self._url, self._payload(documents, query), self.api_key, self.max_retries)
        return self._ranked(documents, _order(data, len(documents)))

    @override
    async def acompress_documents(
        self, documents: Sequence[Document], query: str, callbacks: Callbacks | None = None
    ) -> Sequence[Document]:
        if len(documents) < 2:
            return self._ranked(documents, list(range(len(documents))))
        assert self.async_client is not None  # set by _setup
        data = await _http.apost(self.async_client, self._url, self._payload(documents, query), self.api_key, self.max_retries)
        return self._ranked(documents, _order(data, len(documents)))

    @property
    def _url(self) -> str:
        return f"{self.base_url.rstrip('/')}/decide"

    def _payload(self, documents: Sequence[Document], query: str) -> dict[str, Any]:
        if len(documents) > MAX_DOCUMENTS:
            msg = f"LevantoReranker sorts up to {MAX_DOCUMENTS} documents per call (got {len(documents)})."
            raise ValueError(msg)
        return {
            "content": {"kind": "list", "value": [{"id": str(i), "content": d.page_content} for i, d in enumerate(documents)]},
            "question": {"kind": "sort", "id": "rerank", "instructions": self.instructions.replace("{query}", query)},
        }

    def _ranked(self, documents: Sequence[Document], order: list[int]) -> list[Document]:
        keep = order if self.top_n is None else order[: self.top_n]
        return [
            Document(page_content=documents[i].page_content, metadata={**documents[i].metadata, "rank": rank}, id=documents[i].id)
            for rank, i in enumerate(keep, start=1)
        ]


def _order(data: dict[str, Any], n: int) -> list[int]:
    """Positions from most to least relevant; any id Sage leaves out goes last, in input order."""
    sorted_ids = (data.get("result") or {}).get("sorted") or []
    order = [int(i) for i in sorted_ids if str(i).isdigit() and int(i) < n]
    seen = set(order)
    return list(dict.fromkeys(order)) + [i for i in range(n) if i not in seen]


__all__ = ["LevantoReranker"]
