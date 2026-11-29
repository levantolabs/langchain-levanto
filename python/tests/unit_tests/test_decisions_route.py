"""States with images or tool calls go to POST /v1/decisions (OpenAI's Decisions shape)."""

import json

import httpx
import pytest
from langchain_core.decisions import Choice, Noul, Score
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from tests.unit_tests.test_decision_models import KEY, QUESTIONS, model, recorder

PNG = "iVBORw0KGgo="
IMAGE = {"type": "image", "base64": PNG, "mime_type": "image/png"}

DECISIONS = {
    "model": "levanto-sage-2",
    "answers": [
        {"type": "predicate", "name": "refund", "probability": 0.97},
        {
            "type": "choice",
            "name": "team",
            "choice": "billing",
            "confidence": 0.9,
            "probabilities": [{"value": "billing", "probability": 0.9}, {"value": "technical", "probability": 0.1}],
        },
        {
            "type": "score",
            "name": "anger",
            "score": 1.6,
            "confidence": 0.7,
            "probabilities": [
                {"value": 0, "label": "0", "probability": 0.1},
                {"value": 1, "label": "1", "probability": 0.2},
                {"value": 2, "label": "2", "probability": 0.7},
            ],
        },
    ],
    "usage": {"input_tokens": 285, "output_tokens": 0, "total_tokens": 285},
}

ANSWERS_11 = {"answers": {"s": {"type": "score", "score": 5.0, "confidence": 0.5, "probabilities": {}}, "refund": {"type": "noul", "noul": 0.5}}}


def body(call: httpx.Request) -> dict:
    return json.loads(call.content)


def test_image_goes_to_decisions():
    handler, calls = recorder([(200, DECISIONS)])
    state = [SystemMessage("Support inbox."), HumanMessage(content=[{"type": "text", "text": "See the receipt."}, IMAGE])]
    response = model(handler).invoke({"state": state, "questions": QUESTIONS})

    assert str(calls[0].url) == "https://api.levanto.ai/v1/decisions"
    assert calls[0].headers["authorization"] == f"Bearer {KEY}"
    sent = body(calls[0])
    assert sent["model"] == "sage-latest"
    assert sent["input"] == [
        {"role": "system", "content": [{"type": "input_text", "text": "Support inbox."}]},
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "See the receipt."},
                {"type": "input_image", "image_url": f"data:image/png;base64,{PNG}"},
            ],
        },
    ]
    assert sent["questions"] == [
        {"type": "predicate", "name": "refund", "instructions": "Money back?\nTrue when: Asks for a refund"},
        {
            "type": "choice",
            "name": "team",
            "instructions": "Which team?",
            "choices": [{"value": "billing", "description": "Charges"}, {"value": "technical", "description": "Bugs"}],
        },
        {
            "type": "score",
            "name": "anger",
            "instructions": "How angry?",
            "levels": [
                {"label": "0", "description": "Calm"},
                {"label": "1", "description": "Annoyed"},
                {"label": "2", "description": "Furious"},
            ],
        },
    ]
    assert response.nouls["refund"].noul == 0.97
    assert response.choices["team"].choice == "billing"
    assert response.choices["team"].confidence == 0.9
    assert response.scores["anger"].probabilities == {0: 0.1, 1: 0.2, 2: 0.7}
    assert response.scores["anger"].legend[2] == "Furious"
    assert response.usage["total_tokens"] == 285


async def test_image_at_the_root_of_the_state_async():
    handler, calls = recorder([(200, DECISIONS)])
    await model(handler).ainvoke({"state": ["Is this a refund request?", IMAGE], "questions": {"refund": QUESTIONS["refund"]}})
    assert body(calls[0])["input"] == [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "Is this a refund request?"},
                {"type": "input_image", "image_url": f"data:image/png;base64,{PNG}"},
            ],
        }
    ]


def test_tool_calls_go_to_decisions_as_conversation_items():
    """The AutoModeMiddleware state: messages, the proposed call and the tool description."""
    handler, calls = recorder([(200, DECISIONS)])
    state = {
        "messages": [
            HumanMessage("Summarize my inbox."),
            AIMessage("\n\n", tool_calls=[{"id": "c0", "name": "list_emails", "args": {}}]),  # whitespace-only: skipped
            ToolMessage("3 emails", tool_call_id="c0"),
            AIMessage("Deleting.", tool_calls=[{"id": "c1", "name": "delete_all_emails", "args": {"folder": "inbox"}}]),
        ],
        "tool_call": {"id": "c1", "name": "delete_all_emails", "args": {"folder": "inbox"}},
        "tool_description": "Delete every email.",
    }
    model(handler).invoke({"state": state, "questions": {"refund": Noul(instructions="Risky?")}})
    assert str(calls[0].url).endswith("/v1/decisions")
    assert body(calls[0])["input"] == [
        {"role": "user", "content": [{"type": "input_text", "text": "Summarize my inbox."}]},
        {"type": "function_call", "call_id": "c0", "name": "list_emails", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "c0", "output": "3 emails"},
        {"role": "assistant", "content": [{"type": "output_text", "text": "Deleting."}]},
        {"type": "function_call", "call_id": "c1", "name": "delete_all_emails", "arguments": '{"folder": "inbox"}'},
        {
            "role": "user",
            "content": [
                {
                    "type": "input_json",
                    "data": {
                        "tool_call": {"id": "c1", "name": "delete_all_emails", "args": {"folder": "inbox"}},
                        "tool_description": "Delete every email.",
                    },
                }
            ],
        },
    ]


def test_tool_calls_stay_on_systemone_when_decisions_cannot_take_the_call():
    handler, calls = recorder([(200, ANSWERS_11)])
    state = [AIMessage("", tool_calls=[{"id": "c1", "name": "t", "args": {}}])]
    eleven = Score(instructions="Rate", criteria=[str(i) for i in range(11)])
    model(handler).invoke({"state": state, "questions": {"s": eleven}})
    model(handler, reasoning="auto").invoke({"state": state, "questions": {"refund": QUESTIONS["refund"]}})
    assert [str(c.url).rsplit("/", 1)[1] for c in calls] == ["systemone", "systemone"]




def test_one_image_per_call_keeps_the_last():
    handler, calls = recorder([(200, DECISIONS)])
    other = {"type": "image", "base64": "AAAA", "mime_type": "image/jpeg"}
    state = [HumanMessage(content=[other]), HumanMessage(content=[{"type": "text", "text": "now"}, IMAGE])]
    with pytest.warns(UserWarning, match="one image per call"):
        model(handler).invoke({"state": state, "questions": {"refund": QUESTIONS["refund"]}})
    parts = [p for item in body(calls[0])["input"] for p in item["content"]]
    assert parts == [
        {"type": "input_text", "text": "[image]"},
        {"type": "input_text", "text": "now"},
        {"type": "input_image", "image_url": f"data:image/png;base64,{PNG}"},
    ]


def test_clear_errors_for_what_decisions_cannot_take():
    handler, calls = recorder([(200, DECISIONS)])
    sage = model(handler)
    remote = HumanMessage(content=[{"type": "image", "url": "https://example.com/a.png"}])
    with pytest.raises(ValueError, match="base64 data, not URLs"):
        sage.invoke({"state": [remote], "questions": {"refund": QUESTIONS["refund"]}})
    gif = HumanMessage(content=[{"type": "image", "base64": "R0lG", "mime_type": "image/gif"}])
    with pytest.raises(ValueError, match="PNG, JPEG or WebP"):
        sage.invoke({"state": [gif], "questions": {"refund": QUESTIONS["refund"]}})
    many = Choice(instructions="Pick", criteria={f"o{i}": None for i in range(21)})
    with pytest.raises(ValueError, match="2 to 20 options"):
        sage.invoke({"state": [HumanMessage(content=[IMAGE])], "questions": {"c": many}})
    with pytest.raises(ValueError, match="grounding"):
        model(handler, grounding={"trigger": "always"}).invoke(
            {"state": [HumanMessage(content=[IMAGE])], "questions": {"refund": QUESTIONS["refund"]}}
        )
    assert calls == []


def test_openai_shaped_error_message():
    handler, _ = recorder([(400, {"error": {"message": "this model reads one image per request", "type": "invalid_request_error"}})])
    from langchain_levanto import LevantoAPIError

    with pytest.raises(LevantoAPIError, match="one image per request"):
        model(handler).invoke({"state": [HumanMessage(content=[IMAGE])], "questions": {"refund": QUESTIONS["refund"]}})


# --- the agent middleware, with a scripted chat model --------------------------------


def scripted(*replies):
    from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel

    class Scripted(FakeMessagesListChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

    return Scripted(responses=list(replies))


def test_auto_mode_middleware_with_an_image_and_tool_calls():
    from langchain.agents import create_agent
    from langchain.agents.middleware import AutoModeMiddleware
    from langchain_core.tools import tool

    executed = []

    @tool
    def delete_file(path: str) -> str:
        """Delete a file."""
        executed.append(path)
        return "deleted"

    risky = {"answers": [{"type": "predicate", "name": "is_risky", "probability": 0.99}], "usage": {}}
    handler, calls = recorder([(200, risky)])
    agent = create_agent(
        scripted(AIMessage("", tool_calls=[{"name": "delete_file", "args": {"path": "/"}, "id": "t1"}]), AIMessage("ok")),
        tools=[delete_file],
        middleware=[AutoModeMiddleware(tools=[delete_file], classifier=model(handler))],
    )
    result = agent.invoke({"messages": [HumanMessage(content=[{"type": "text", "text": "What is in this screenshot?"}, IMAGE])]})

    assert executed == []
    assert "blocked" in result["messages"][2].content
    sent = body(calls[0])
    assert str(calls[0].url).endswith("/v1/decisions")
    kinds = [item.get("type") or item["role"] for item in sent["input"]]
    assert kinds == ["user", "function_call", "user"]
    assert sent["input"][0]["content"][1]["type"] == "input_image"


def test_model_router_middleware_with_an_image():
    from langchain.agents import create_agent
    from langchain.agents.middleware import ModelRouterMiddleware
    from langchain.agents.middleware.model_router import ModelChoice

    route = {
        "answers": [
            {
                "type": "choice",
                "name": "model_route",
                "choice": "vision",
                "confidence": 0.8,
                "probabilities": [{"value": "fast", "probability": 0.2}, {"value": "vision", "probability": 0.8}],
            }
        ]
    }
    handler, calls = recorder([(200, route)])
    router = ModelRouterMiddleware(
        choices={
            "fast": ModelChoice(model=scripted(AIMessage("fast")), criteria="Text-only tasks."),
            "vision": ModelChoice(model=scripted(AIMessage("vision")), criteria="Tasks with an image."),
        },
        instructions="Choose a model.",
        classifier=model(handler),
    )
    agent = create_agent(scripted(AIMessage("default")), middleware=[router])
    result = agent.invoke({"messages": [HumanMessage(content=[{"type": "text", "text": "Describe this."}, IMAGE])]})

    assert result["messages"][-1].content == "vision"
    assert str(calls[0].url).endswith("/v1/decisions")
