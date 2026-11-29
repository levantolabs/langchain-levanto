"""JSON POST with retries, shared by the Sage tools and the reranker."""

from __future__ import annotations

import asyncio
import time
from typing import Any

import httpx
from pydantic import SecretStr

from langchain_levanto._version import USER_AGENT
from langchain_levanto.decision_models import _RETRY_STATUS, _backoff, _error

_NETWORK_ERRORS = (httpx.ConnectError, httpx.RemoteProtocolError, httpx.ReadError)


def headers(api_key: SecretStr) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {api_key.get_secret_value()}",
        "Content-Type": "application/json",
        "User-Agent": USER_AGENT,
    }


def post(client: httpx.Client, url: str, payload: Any, api_key: SecretStr, max_retries: int) -> Any:
    for attempt in range(max_retries + 1):
        try:
            response = client.post(url, json=payload, headers=headers(api_key))
        except _NETWORK_ERRORS:
            if attempt == max_retries:
                raise
            time.sleep(_backoff(attempt))
            continue
        if response.status_code in _RETRY_STATUS and attempt < max_retries:
            time.sleep(_backoff(attempt, response))
            continue
        if response.status_code >= 400:
            raise _error(response)
        return response.json()
    raise AssertionError("unreachable")  # pragma: no cover


async def apost(client: httpx.AsyncClient, url: str, payload: Any, api_key: SecretStr, max_retries: int) -> Any:
    for attempt in range(max_retries + 1):
        try:
            response = await client.post(url, json=payload, headers=headers(api_key))
        except _NETWORK_ERRORS:
            if attempt == max_retries:
                raise
            await asyncio.sleep(_backoff(attempt))
            continue
        if response.status_code in _RETRY_STATUS and attempt < max_retries:
            await asyncio.sleep(_backoff(attempt, response))
            continue
        if response.status_code >= 400:
            raise _error(response)
        return response.json()
    raise AssertionError("unreachable")  # pragma: no cover
