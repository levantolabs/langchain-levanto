import json

import httpx
import pytest
from langchain_core.documents import Document
from langchain_core.messages import ToolCall

from langchain_levanto import LevantoDecideTool, LevantoReranker

KEY = "lv_live_test"


def mock(*replies):
    calls = []
    replies = list(replies)

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        status, body = replies.pop(0) if len(replies) > 1 else replies[0]
        return httpx.Response(status, json=body)

    t = httpx.MockTransport(handler)
    return {"api_key": KEY, "client": httpx.Client(transport=t), "async_client": httpx.AsyncClient(transport=t)}, calls


DOCS = [
    Document("Bananas are yellow.", metadata={"src": "a"}),
    Document("Paris is the capital of France.", metadata={"src": "b"}),
    Document("The Eiffel Tower is in Paris.", metadata={"src": "c"}),
]
SORTED = {"id": "rerank", "kind": "sort", "result": {"sorted": ["1", "2", "0"], "confidence": 0.76}, "meta": {}}


def test_reranker_sorts_with_decide_and_keeps_top_n():
    kwargs, calls = mock((200, SORTED))
    out = LevantoReranker(top_n=2, **kwargs).compress_documents(DOCS, "capital of France?")
    body = json.loads(calls[0].content)
    assert str(calls[0].url) == "https://api.levanto.ai/decide"
    assert body == {
        "content": {"kind": "list", "value": [{"id": str(i), "content": d.page_content} for i, d in enumerate(DOCS)]},
        "question": {"kind": "sort", "id": "rerank", "instructions": "Most relevant to this query first: capital of France?"},
    }
    assert [d.metadata for d in out] == [{"src": "b", "rank": 1}, {"src": "c", "rank": 2}]
    assert DOCS[1].metadata == {"src": "b"}  # inputs are not changed


async def test_reranker_async_keeps_all_and_appends_missing_ids():
    kwargs, _ = mock((200, {"result": {"sorted": ["2"]}}))
    out = await LevantoReranker(top_n=None, **kwargs).acompress_documents(DOCS, "q")
    assert [d.metadata["src"] for d in out] == ["c", "a", "b"]


def test_reranker_limits():
    kwargs, calls = mock((200, SORTED))
    reranker = LevantoReranker(**kwargs)
    assert reranker.compress_documents(DOCS[:1], "q")[0].metadata["rank"] == 1
    with pytest.raises(ValueError, match="up to 120"):
        reranker.compress_documents([Document("x")] * 121, "q")
    assert calls == []


@pytest.mark.parametrize(
    ("args", "question", "reply", "answer"),
    [
        (
            {"kind": "yesno", "instructions": "Refund?", "content": "Refund me"},
            {"kind": "yesno", "id": "yesno", "instructions": "Refund?"},
            {"answer": "yes", "probability": 0.99},
            {"answer": "yes", "probability": 0.99},
        ),
        (
            {"kind": "choice", "instructions": "Team?", "content": "x", "options": ["billing", "tech"]},
            {"kind": "choice", "id": "choice", "instructions": "Team?", "options": [{"option": "billing"}, {"option": "tech"}]},
            {"chosen": "billing", "probability": 0.9, "probabilities": []},
            {"choice": "billing", "probability": 0.9},
        ),
        (
            {"kind": "scale", "instructions": "Urgency?", "content": "x", "levels": ["low", "mid", "high"]},
            {
                "kind": "scale",
                "id": "scale",
                "instructions": "Urgency?",
                "levels": [{"level": 0, "description": "low"}, {"level": 1, "description": "mid"}, {"level": 2, "description": "high"}],
            },
            {"expectation": 1.8, "confidence": 0.8},
            {"level": "high", "score": 1.8, "confidence": 0.8},
        ),
        (
            {"kind": "tags", "instructions": "Topics?", "content": "x", "tags": ["billing", "bug"]},
            {"kind": "tags", "id": "tags", "instructions": "Topics?", "tags": [{"id": "billing"}, {"id": "bug"}]},
            {"tags": [{"id": "billing", "probability": 0.99999, "applies": True}, {"id": "bug", "probability": 0.1, "applies": False}]},
            {"tags": {"billing": 1.0, "bug": 0.1}},
        ),
    ],
)
def test_decide_tool_kinds(args, question, reply, answer):
    kwargs, calls = mock((200, {"result": reply}))
    content = LevantoDecideTool(**kwargs).invoke(args)
    body = json.loads(calls[0].content)
    assert str(calls[0].url) == "https://api.levanto.ai/decide"
    assert body == {"content": args["content"], "question": question}
    assert json.loads(content) == answer


async def test_decide_tool_sort_in_an_agent_tool_call():
    kwargs, calls = mock((200, {"result": {"sorted": ["1", "0"], "confidence": 0.7}}))
    call = ToolCall(
        name="levanto_decide",
        args={"kind": "sort", "instructions": "Most urgent first", "items": ["Typo on page", "Site down"]},
        id="t1",
        type="tool_call",
    )
    message = await LevantoDecideTool(**kwargs).ainvoke(call)
    assert json.loads(calls[0].content)["content"]["value"][1] == {"id": "1", "content": "Site down"}
    assert json.loads(message.content) == {"sorted": ["Site down", "Typo on page"], "confidence": 0.7}
    assert message.artifact["result"]["sorted"] == ["1", "0"]


def test_decide_tool_says_what_is_missing():
    kwargs, calls = mock((200, {}))
    tool = LevantoDecideTool(**kwargs)
    with pytest.raises(ValueError, match="needs `options`"):
        tool.invoke({"kind": "choice", "instructions": "Team?", "content": "x"})
    with pytest.raises(ValueError, match="needs `content`"):
        tool.invoke({"kind": "yesno", "instructions": "Refund?"})
    assert calls == []
