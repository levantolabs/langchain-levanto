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


PNG_URI = "data:image/png;base64,iVBORw0KGgo="
BATCH = {
    "results": [
        {
            "answers": [
                {"ok": True, "result": {"id": "refund", "kind": "yesno", "result": {"answer": "yes", "probability": 0.82}}},
                {"ok": False, "result": None, "error": "failed"},
            ]
        },
        {"answers": [{"ok": True, "result": {"id": "q1", "kind": "sort", "result": {"sorted": ["1", "0"]}}}]},
    ],
    "meta": {"request_count": 2, "question_count": 3},
}


def test_decide_batch_sends_every_kind_in_one_request():
    kwargs, calls = mock((200, BATCH))
    data = LevantoDecideTool(**kwargs).decide_batch(
        [
            {
                "content": "Charged twice, app crashes.",
                "questions": [
                    {"kind": "yesno", "id": "refund", "instructions": "Refund?"},
                    {"kind": "choice", "instructions": "Team?", "options": ["billing", "tech"]},
                    {"kind": "scale", "instructions": "Urgency?", "levels": ["low", "high"]},
                    {"kind": "tags", "tags": ["billing", "bug"], "grounding": {"trigger": "never"}},
                ],
            },
            {"items": ["Typo", "Site down"], "questions": [{"kind": "sort", "instructions": "Most urgent first"}]},
            {"image": PNG_URI, "content": "Screenshot from a ticket.", "questions": [{"kind": "yesno", "instructions": "An error?"}]},
        ],
        reasoning="auto",
    )
    assert str(calls[0].url) == "https://api.levanto.ai/decide/batch"
    assert json.loads(calls[0].content) == {
        "requests": [
            {
                "content": "Charged twice, app crashes.",
                "questions": [
                    {"kind": "yesno", "id": "refund", "instructions": "Refund?"},
                    {"kind": "choice", "id": "q2", "instructions": "Team?", "options": [{"option": "billing"}, {"option": "tech"}]},
                    {
                        "kind": "scale",
                        "id": "q3",
                        "instructions": "Urgency?",
                        "levels": [{"level": 0, "description": "low"}, {"level": 1, "description": "high"}],
                    },
                    {"kind": "tags", "id": "q4", "tags": [{"id": "billing"}, {"id": "bug"}], "grounding": {"trigger": "never"}},
                ],
            },
            {
                "content": {"kind": "list", "value": [{"id": "0", "content": "Typo"}, {"id": "1", "content": "Site down"}]},
                "questions": [{"kind": "sort", "id": "q1", "instructions": "Most urgent first"}],
            },
            {
                "content": {"kind": "image", "media": PNG_URI, "text": "Screenshot from a ticket."},
                "questions": [{"kind": "yesno", "id": "q1", "instructions": "An error?"}],
            },
        ],
        "reasoning": "auto",
    }
    assert data["results"][0]["answers"][0]["result"]["result"]["probability"] == 0.82
    assert data["results"][0]["answers"][1]["ok"] is False


async def test_async_decide_batch_retries():
    kwargs, calls = mock((503, {"detail": "busy"}), (200, BATCH))
    data = await LevantoDecideTool(**kwargs).adecide_batch([{"content": "x", "questions": [{"kind": "yesno", "instructions": "?"}]}])
    assert len(calls) == 2
    assert "reasoning" not in json.loads(calls[1].content)
    assert data["meta"]["request_count"] == 2


@pytest.mark.parametrize(
    ("requests", "match"),
    [
        ([], "list of groups"),
        ({"content": "x", "questions": []}, "list of groups"),
        ([{"content": "x", "questions": []}], "at least 1"),
        ([{"content": "x", "questions": [{"kind": "yesno", "instructions": "?", "extra": 1}]}], "extra"),
        ([{"questions": [{"kind": "yesno", "instructions": "?"}]}], "requests\\[0\\]: give the text"),
        ([{"content": "x", "questions": [{"kind": "yesno"}]}], "needs `instructions`"),
        ([{"content": "x", "questions": [{"kind": "choice", "instructions": "?"}]}], "needs `options`"),
        ([{"content": "x", "questions": [{"kind": "yesno", "id": "a", "instructions": "?"}] * 2}], "used twice"),
        ([{"items": ["a", "b"], "questions": [{"kind": "sort", "instructions": "?"}, {"kind": "yesno", "instructions": "?"}]}], "only sort"),
        ([{"content": "x", "items": ["a", "b"], "questions": [{"kind": "sort", "instructions": "?"}]}], "not in content"),
        ([{"content": "x", "items": ["a", "b"], "questions": [{"kind": "yesno", "instructions": "?"}]}], "`items` are for sort"),
        ([{"items": ["a", "b"], "questions": [{"kind": "sort", "instructions": "?", "grounding": {}}]}], "`grounding` doesn't"),
        ([{"image": "https://x/y.png", "questions": [{"kind": "yesno", "instructions": "?"}]}], "data:"),
        ([{"image": PNG_URI, "questions": [{"kind": "yesno", "instructions": "?", "grounding": {}}]}], "`grounding` doesn't"),
        ([{"image": PNG_URI, "questions": [{"kind": "choice", "instructions": "?", "options": list("abcdefghijklmnopqrstu")}]}], "up to 20"),
    ],
)
def test_decide_batch_says_what_is_wrong(requests, match):
    kwargs, calls = mock((200, BATCH))
    with pytest.raises(ValueError, match=match):
        LevantoDecideTool(**kwargs).decide_batch(requests)
    assert calls == []


def test_decide_batch_rejects_unknown_reasoning():
    kwargs, calls = mock((200, BATCH))
    with pytest.raises(ValueError, match="off, auto or on"):
        LevantoDecideTool(**kwargs).decide_batch([{"content": "x", "questions": [{"kind": "yesno", "instructions": "?"}]}], "max")  # type: ignore[arg-type]
    assert calls == []
