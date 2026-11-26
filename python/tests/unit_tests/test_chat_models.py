import json

import httpx
import pytest
from pydantic import BaseModel

from langchain_levanto import ChatLevanto

KEY = "lv_live_test"

COMPLETION = {
    "id": "c1",
    "object": "chat.completion",
    "created": 1764000000,
    "model": "deepseek/deepseek-v4-flash",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
}


def chat(handler, **kwargs) -> ChatLevanto:
    return ChatLevanto(api_key=KEY, http_client=httpx.Client(transport=httpx.MockTransport(handler)), **kwargs)


def recorder(body=COMPLETION):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json=body)

    return handler, calls


def test_defaults_and_router_fields():
    handler, calls = recorder()
    result = chat(handler, target="economy", routing={"cost_quality_tradeoff": 3}).invoke("Reply with ok.")
    request = calls[0]
    assert str(request.url) == "https://api.levanto.ai/v1/chat/completions"
    assert request.headers["authorization"] == f"Bearer {KEY}"
    assert request.headers["user-agent"].startswith("langchain-levanto/")
    body = json.loads(request.content)
    assert body["model"] == "auto"
    assert body["target"] == "economy"
    assert body["routing"] == {"cost_quality_tradeoff": 3}
    assert result.content == "ok"
    assert result.response_metadata["model_name"] == "deepseek/deepseek-v4-flash"


def test_never_uses_openai_env(monkeypatch):
    monkeypatch.delenv("LEVANTO_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://openai.example/v1")
    with pytest.raises(ValueError, match="LEVANTO_API_KEY"):
        ChatLevanto()

    monkeypatch.setenv("LEVANTO_API_KEY", "lv_live_env")
    monkeypatch.setenv("LEVANTO_BASE_URL", "https://example.test")
    handler, calls = recorder()
    ChatLevanto(http_client=httpx.Client(transport=httpx.MockTransport(handler))).invoke("x")
    assert calls[0].headers["authorization"] == "Bearer lv_live_env"
    assert str(calls[0].url) == "https://example.test/v1/chat/completions"


def test_pinned_model_and_structured_output():
    class City(BaseModel):
        name: str

    body = {**COMPLETION, "choices": [{**COMPLETION["choices"][0], "message": {"role": "assistant", "content": '{"name":"Rome"}'}}]}
    handler, calls = recorder(body)
    llm = chat(handler, model="deepseek/deepseek-v4-flash")
    city = llm.with_structured_output(City).invoke("A city.")
    sent = json.loads(calls[0].content)
    assert sent["model"] == "deepseek/deepseek-v4-flash"
    assert sent["response_format"]["type"] == "json_schema"
    assert city == City(name="Rome")


def test_ls_params_and_secrets():
    handler, _ = recorder()
    llm = chat(handler)
    assert llm._get_ls_params()["ls_provider"] == "levanto"
    assert llm._llm_type == "levanto-chat"
    from langchain_core.load import dumps

    assert KEY not in dumps(llm)
