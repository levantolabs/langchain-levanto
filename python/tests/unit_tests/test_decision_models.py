import json

import httpx
import pytest
from langchain_core.decisions import Box, Choice, Noul, NoulCriteria, Score
from langchain_core.messages import AIMessage, HumanMessage

from langchain_levanto import LevantoAPIError, LevantoDecisionModel

KEY = "lv_live_test"

ANSWERS = {
    "model": "levanto-sage-2",
    "answers": {
        "refund": {"type": "noul", "noul": 0.997, "confidence": 0.997},
        "team": {
            "type": "choice",
            "choice": "billing",
            "probabilities": {"billing": 0.95, "technical": 0.05},
        },
        "anger": {
            "type": "score",
            "score": 1.69,
            "confidence": 0.70,
            "legend": {"0": "Calm", "1": "Annoyed", "2": "Furious"},
            "probabilities": {"0": 0.01, "1": 0.29, "2": 0.70},
        },
    },
    "usage": {"input_tokens": 239, "output_tokens": 0},
}

QUESTIONS = {
    "refund": Noul(instructions="Money back?", criteria=NoulCriteria(true="Asks for a refund")),
    "team": Choice(instructions="Which team?", criteria={"billing": "Charges", "technical": "Bugs"}),
    "anger": Score(instructions="How angry?", criteria=["Calm", "Annoyed", "Furious"]),
}


def recorder(responses):
    calls = []
    queue = list(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        item = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(item, Exception):
            raise item
        status, body, headers = item if len(item) == 3 else (*item, {})
        return httpx.Response(status, json=body, headers=headers)

    return handler, calls


def model(handler, **kwargs) -> LevantoDecisionModel:
    transport = httpx.MockTransport(handler)
    return LevantoDecisionModel(
        api_key=KEY,
        client=httpx.Client(transport=transport),
        async_client=httpx.AsyncClient(transport=transport),
        **kwargs,
    )


def test_request_and_answers():
    handler, calls = recorder([(200, ANSWERS, {"x-request-id": "req_1"})])
    sage = model(handler, reasoning="auto")
    state = [HumanMessage("I was charged twice, refund me!"), AIMessage("Let me check.")]
    response = sage.invoke({"state": state, "questions": QUESTIONS})

    request = calls[0]
    assert str(request.url) == "https://api.levanto.ai/v1/systemone"
    assert request.headers["authorization"] == f"Bearer {KEY}"
    assert request.headers["user-agent"].startswith("langchain-levanto/")
    body = json.loads(request.content)
    assert body["model"] == "sage-latest"
    assert body["state"] == [
        {"role": "user", "content": "I was charged twice, refund me!"},
        {"role": "assistant", "content": "Let me check."},
    ]
    assert body["questions"]["refund"] == {
        "type": "noul",
        "instructions": "Money back?",
        "criteria": {"true": "Asks for a refund"},
    }
    assert body["questions"]["anger"]["criteria"] == ["Calm", "Annoyed", "Furious"]
    assert body["provider"] == {"options": {"levanto": {"reasoning": "auto"}}}

    assert response.model == "levanto-sage-2"
    assert response.request_id == "req_1"
    assert response.nouls["refund"].noul == 0.997
    # Missing confidence falls back to the top probability.
    assert response.choices["team"].choice == "billing"
    assert response.choices["team"].confidence == 0.95
    assert response.scores["anger"].probabilities == {0: 0.01, 1: 0.29, 2: 0.70}
    assert response.scores["anger"].legend[2] == "Furious"
    assert response.usage["total_tokens"] == 239


async def test_async_and_retry_after_503():
    handler, calls = recorder([(503, {"detail": "busy"}, {"retry-after": "0"}), (200, ANSWERS)])
    sage = model(handler)
    response = await sage.ainvoke({"state": "refund please", "questions": {"refund": QUESTIONS["refund"]}})
    assert len(calls) == 2
    assert response.nouls["refund"].noul == 0.997
    assert "provider" not in json.loads(calls[0].content)


def test_retries_a_dropped_connection_then_gives_up():
    handler, calls = recorder([httpx.ConnectError("reset")])
    sage = model(handler, max_retries=1)
    with pytest.raises(httpx.ConnectError):
        sage.invoke({"state": "x", "questions": {"refund": QUESTIONS["refund"]}})
    assert len(calls) == 2


def test_error_messages():
    detail = [{"loc": ["body", "questions"], "msg": "score levels can't be null"}]
    handler, _ = recorder([(422, {"detail": detail})])
    with pytest.raises(LevantoAPIError, match="score levels can't be null") as err:
        model(handler).invoke({"state": "x", "questions": {"refund": QUESTIONS["refund"]}})
    assert err.value.status_code == 422

    handler, _ = recorder([(402, {"title": "Payment required", "code": "payment_required"})])
    with pytest.raises(LevantoAPIError, match=r"402 \(payment_required\)"):
        model(handler).invoke({"state": "x", "questions": {"refund": QUESTIONS["refund"]}})


def test_rejects_box_images_and_missing_answers():
    handler, calls = recorder([(200, ANSWERS)])
    sage = model(handler)
    with pytest.raises(ValueError, match="Box"):
        sage.invoke({"state": "x", "questions": {"where": Box(instructions="Find the logo")}})
    image = HumanMessage(content=[{"type": "image", "base64": "AAAA", "mime_type": "image/png"}])
    with pytest.raises(ValueError, match="POST /decide"):
        sage.invoke({"state": [image], "questions": {"refund": QUESTIONS["refund"]}})
    assert calls == []
    with pytest.raises(LevantoAPIError, match="no answer"):
        sage.invoke({"state": "x", "questions": {"other": QUESTIONS["refund"]}})


def test_key_from_env(monkeypatch):
    monkeypatch.setenv("LEVANTO_API_KEY", "lv_live_env")
    monkeypatch.setenv("LEVANTO_BASE_URL", "https://example.test/")
    handler, calls = recorder([(200, ANSWERS)])
    transport = httpx.MockTransport(handler)
    LevantoDecisionModel(client=httpx.Client(transport=transport)).invoke(
        {"state": "x", "questions": {"refund": QUESTIONS["refund"]}}
    )
    assert calls[0].headers["authorization"] == "Bearer lv_live_env"
    assert str(calls[0].url) == "https://example.test/v1/systemone"


def test_missing_key(monkeypatch):
    monkeypatch.delenv("LEVANTO_API_KEY", raising=False)
    with pytest.raises(ValueError, match="LEVANTO_API_KEY"):
        LevantoDecisionModel()


def test_key_is_not_serialized():
    handler, _ = recorder([(200, ANSWERS)])
    from langchain_core.load import dumps

    assert KEY not in dumps(model(handler))
