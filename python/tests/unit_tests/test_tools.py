import json

import httpx
import pytest
from langchain_core.messages import ToolCall

from langchain_levanto import LevantoAPIError, LevantoExtractTool

KEY = "lv_live_test"

RESPONSE = {
    "values": {"total": {"amount": 540.0, "currency": "EUR"}, "products": ["Service", "Kit"], "po": None},
    "results": {
        "total": {"value": {"amount": 540.0, "currency": "EUR"}, "text": "540.00 EUR", "start": 1, "end": 2, "probability": 0.99},
        "products": {"values": [{"value": "Service", "text": "Service", "probability": 0.92}, {"value": "Kit", "text": "Kit", "probability": 0.91}]},
        "po": {"value": None, "text": None, "probability": 1.0},
    },
    "meta": {"model": "levanto-sage-2"},
}

FIELDS = {"total": {"type": "money"}, "products": ["a product billed"], "po": "purchase order number"}


def transport(*replies, calls):
    replies = list(replies)

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        reply = replies.pop(0) if len(replies) > 1 else replies[0]
        if isinstance(reply, Exception):
            raise reply
        status, body = reply
        return httpx.Response(status, json=body)

    return httpx.MockTransport(handler)


def make(calls, *replies, **kwargs):
    t = transport(*replies, calls=calls)
    return LevantoExtractTool(api_key=KEY, client=httpx.Client(transport=t), async_client=httpx.AsyncClient(transport=t), **kwargs)


def test_fixed_fields_take_only_content():
    calls = []
    tool = make(calls, (200, RESPONSE), fields=FIELDS)
    assert tool.name == "levanto_extract"
    assert set(tool.args) == {"content"}
    assert "total, products, po" in tool.description
    data = tool.extract("INVOICE ...")
    body = json.loads(calls[0].content)
    assert str(calls[0].url) == "https://api.levanto.ai/v1/extract"
    assert calls[0].headers["authorization"] == f"Bearer {KEY}"
    assert calls[0].headers["user-agent"].startswith("langchain-levanto/")
    assert body == {"content": "INVOICE ...", "extract": FIELDS}
    assert data["values"]["total"] == {"amount": 540.0, "currency": "EUR"}


def test_agent_tool_call_returns_values_sources_and_artifact():
    calls = []
    tool = make(calls, (200, RESPONSE))
    assert set(tool.args) == {"content", "fields"}
    message = tool.invoke(ToolCall(name="levanto_extract", args={"content": "INVOICE ...", "fields": FIELDS}, id="t1", type="tool_call"))
    assert message.tool_call_id == "t1"
    assert json.loads(message.content) == {
        "values": {"total": {"amount": 540.0, "currency": "EUR"}, "products": ["Service", "Kit"], "po": None},
        "sources": {
            "total": {"text": "540.00 EUR", "probability": 0.99},
            "products": [{"text": "Service", "probability": 0.92}, {"text": "Kit", "probability": 0.91}],
            "po": None,
        },
    }
    assert message.artifact == RESPONSE


async def test_async_retries_503_then_succeeds():
    calls = []
    tool = make(calls, (503, {"detail": "busy"}), (200, RESPONSE), fields=FIELDS)
    data = await tool.aextract("INVOICE ...")
    assert len(calls) == 2
    assert data["values"]["po"] is None


def test_errors_and_validation():
    calls = []
    tool = make(calls, (413, {"detail": "Content plus definitions exceed 16384 tokens"}), fields=FIELDS)
    with pytest.raises(LevantoAPIError, match="413: Content plus definitions"):
        tool.extract("x")
    assert len(calls) == 1
    open_tool = make(calls, (200, RESPONSE))
    with pytest.raises(ValueError, match="Say which fields"):
        open_tool.extract("x")
    with pytest.raises(ValueError, match="document's text"):
        open_tool.extract("  ", FIELDS)
    with pytest.raises(ValueError, match="at least one field"):
        LevantoExtractTool(api_key=KEY, fields={})
    assert len(calls) == 1


def test_key_from_env_and_not_serialized(monkeypatch):
    monkeypatch.setenv("LEVANTO_API_KEY", "lv_live_env")
    monkeypatch.setenv("LEVANTO_BASE_URL", "https://example.test/")
    tool = LevantoExtractTool(fields=FIELDS)
    assert tool._endpoint == "https://example.test/v1/extract"
    assert "lv_live_env" not in repr(tool)
    monkeypatch.delenv("LEVANTO_API_KEY")
    with pytest.raises(ValueError, match="LEVANTO_API_KEY"):
        LevantoExtractTool()


BATCH = {
    "results": [
        {"ok": True, "values": RESPONSE["values"], "results": RESPONSE["results"]},
        {"ok": False, "error": "Content plus definitions exceed 16384 tokens"},
    ],
    "meta": {"model": "levanto-sage-2"},
}


def test_extract_batch_sends_one_request():
    calls = []
    tool = make(calls, (200, BATCH), fields=FIELDS)
    data = tool.extract_batch(["INVOICE 1", "INVOICE 2"])
    assert str(calls[0].url) == "https://api.levanto.ai/v1/extract/batch"
    assert json.loads(calls[0].content) == {"contents": ["INVOICE 1", "INVOICE 2"], "extract": FIELDS}
    assert data["results"][0]["values"]["total"] == {"amount": 540.0, "currency": "EUR"}
    assert data["results"][1]["ok"] is False
    open_tool = make(calls, (200, BATCH))
    open_tool.extract_batch(("A",), {"po": "purchase order number"})
    assert json.loads(calls[1].content) == {"contents": ["A"], "extract": {"po": "purchase order number"}}


async def test_async_extract_batch_and_validation():
    calls = []
    tool = make(calls, (503, {"detail": "busy"}), (200, BATCH), fields=FIELDS)
    data = await tool.aextract_batch(["INVOICE 1", "INVOICE 2"])
    assert len(calls) == 2
    assert len(data["results"]) == 2
    for bad, match in [("one string", "list of 1 to 64"), ([], "list of 1 to 64"), (["x"] * 65, "list of 1 to 64"), (["ok", " "], "document's text")]:
        with pytest.raises(ValueError, match=match):
            tool.extract_batch(bad)
    with pytest.raises(ValueError, match="Say which fields"):
        make(calls, (200, BATCH)).extract_batch(["x"])
    assert len(calls) == 2
