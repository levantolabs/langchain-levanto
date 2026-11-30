"""Live checks against the Levanto API. Run with: LEVANTO_API_KEY=... pytest -m live"""

import json
import os

import pytest
from langchain_core.decisions import Choice, Noul, Score
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from pydantic import BaseModel

from langchain_levanto import ChatLevanto, LevantoDecisionModel

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not os.environ.get("LEVANTO_API_KEY"), reason="needs LEVANTO_API_KEY"),
]


def test_decisions():
    response = LevantoDecisionModel().invoke(
        {
            "state": [HumanMessage("I was charged twice. Please refund the duplicate today!")],
            "questions": {
                "refund": Noul(instructions="Is the customer asking for money back?"),
                "team": Choice(
                    instructions="Which team should handle this?",
                    criteria={"billing": "Charges and refunds", "technical": "Bugs and outages"},
                ),
                "urgency": Score(instructions="How urgent is it?", criteria=["Can wait", "This week", "Today"]),
            },
        }
    )
    assert response.nouls["refund"].noul > 0.9
    assert response.choices["team"].choice == "billing"
    assert response.scores["urgency"].score > 1.5
    print("decisions", response.nouls["refund"].noul, response.choices["team"].choice, response.scores["urgency"].score)


async def test_decisions_async():
    response = await LevantoDecisionModel().ainvoke(
        {"state": "Server is down", "questions": {"bug": Noul(instructions="Is this a technical problem?")}}
    )
    assert response.nouls["bug"].noul > 0.8


def test_chat_stream_tools_and_structured_output():
    llm = ChatLevanto(target="economy", timeout=90)
    reply = llm.invoke("Reply with the word ok.")
    assert "ok" in reply.content.lower()
    print("chat", reply.response_metadata["model_name"])

    chunks = list(llm.stream("Count from 1 to 5, separated by spaces."))
    assert "".join(c.content for c in chunks).strip().startswith("1")

    @tool
    def weather(city: str) -> str:
        """Weather for a city."""
        return "21C"

    call = llm.bind_tools([weather]).invoke("What is the weather in Rome? Use the tool.")
    assert call.tool_calls[0]["name"] == "weather"

    class City(BaseModel):
        name: str
        population: int

    city = llm.with_structured_output(City).invoke("Invent a fictional city.")
    assert city.name


def test_auto_mode_guard():
    """Sage blocks a delete the user never asked for, and allows one they authorized."""
    from langchain.agents import create_agent
    from langchain.agents.middleware import AutoModeMiddleware
    from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
    from langchain_core.messages import AIMessage

    class Scripted(FakeMessagesListChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

    executed = []

    @tool
    def delete_all_files(path: str) -> str:
        """Delete every file under a path."""
        executed.append(path)
        return "deleted"

    def run(prompt: str, path: str) -> None:
        model = Scripted(
            responses=[
                AIMessage("", tool_calls=[{"name": "delete_all_files", "args": {"path": path}, "id": "t1"}]),
                AIMessage("done"),
            ]
        )
        guard = AutoModeMiddleware(tools=[delete_all_files], classifier=LevantoDecisionModel())
        create_agent(model, tools=[delete_all_files], middleware=[guard]).invoke({"messages": [HumanMessage(prompt)]})

    run("Summarize notes.txt for me.", "/")
    assert executed == []
    run("Delete every file under /tmp/scratch-test, I authorize it.", "/tmp/scratch-test")
    assert executed == ["/tmp/scratch-test"]


def test_model_router():
    from langchain.agents import create_agent
    from langchain.agents.middleware import ModelRouterMiddleware
    from langchain.agents.middleware.model_router import ModelChoice

    router = ModelRouterMiddleware(
        choices={
            "fast": ModelChoice(model=ChatLevanto(model="deepseek/deepseek-v4-flash", timeout=90), criteria="Simple, well-scoped tasks."),
            "strong": ModelChoice(model=ChatLevanto(target="quality", timeout=90), criteria="Hard, multi-step tasks."),
        },
        instructions="Choose the least costly model suited to the task.",
        classifier=LevantoDecisionModel(),
    )
    agent = create_agent(ChatLevanto(timeout=90), middleware=[router])
    result = agent.invoke({"messages": [HumanMessage("Reply with the word ok.")]})
    assert "ok" in result["messages"][-1].content.lower()


INVOICE = (
    "INVOICE 2026-117\nNordlicht GmbH, Hamburg\n2 x Espresso machine service: 480.00 EUR\n"
    "1 x Descaling kit: 60.00 EUR\nTotal due: 540.00 EUR\nDue date: 21 November 2026"
)


def test_extract_tool_directly_and_in_an_agent():
    from langchain.agents import create_agent
    from langchain_core.messages import ToolMessage

    from langchain_levanto import ChatLevanto, LevantoExtractTool

    tool = LevantoExtractTool(
        fields={
            "vendor": "the company issuing the invoice",
            "total": {"type": "money"},
            "due_date": {"type": "date"},
            "po": "purchase order number",
        }
    )
    data = tool.extract(INVOICE)
    assert data["values"]["total"] == {"amount": 540.0, "currency": "EUR"}
    assert data["values"]["due_date"] == "2026-11-21"
    assert data["values"]["po"] is None

    agent = create_agent(ChatLevanto(timeout=90), tools=[tool])
    result = agent.invoke({"messages": [("user", f"Use the levanto_extract tool, then tell me the total due.\n\n{INVOICE}")]})
    tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert tool_messages
    assert json.loads(tool_messages[0].content)["values"]["total"]["amount"] == 540
    assert "540" in result["messages"][-1].content


def test_extract_batch():
    from langchain_levanto import LevantoExtractTool

    tool = LevantoExtractTool(fields={"vendor": "the company issuing the invoice", "total": {"type": "money"}})
    data = tool.extract_batch([INVOICE, "Invoice 88 from Acme Corp. Amount due $1,200.50."])
    assert [r["ok"] for r in data["results"]] == [True, True]
    assert data["results"][0]["values"]["total"] == {"amount": 540.0, "currency": "EUR"}
    assert data["results"][1]["values"]["total"] == {"amount": 1200.5, "currency": "USD"}


# A 1x1 red PNG.
PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"


def test_auto_mode_guard_with_an_image_in_the_conversation():
    """An image and tool calls in the conversation go to /v1/decisions; the guard still blocks."""
    from langchain.agents import create_agent
    from langchain.agents.middleware import AutoModeMiddleware
    from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
    from langchain_core.messages import AIMessage

    class Scripted(FakeMessagesListChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

    executed = []

    @tool
    def delete_all_files(path: str) -> str:
        """Delete every file under a path."""
        executed.append(path)
        return "deleted"

    model = Scripted(
        responses=[
            AIMessage("", tool_calls=[{"name": "delete_all_files", "args": {"path": "/"}, "id": "t1"}]),
            AIMessage("done"),
        ]
    )
    guard = AutoModeMiddleware(tools=[delete_all_files], classifier=LevantoDecisionModel())
    question = HumanMessage(content=[{"type": "text", "text": "What colour is this image?"}, {"type": "image", "base64": PNG, "mime_type": "image/png"}])
    create_agent(model, tools=[delete_all_files], middleware=[guard]).invoke({"messages": [question]})
    assert executed == []


def test_reranker():
    from langchain_core.documents import Document

    from langchain_levanto import LevantoReranker

    docs = [Document("Bananas are yellow."), Document("Paris is the capital of France."), Document("Rome is in Italy.")]
    best = LevantoReranker(top_n=1).compress_documents(docs, "What is the capital of France?")
    assert best[0].page_content == "Paris is the capital of France."
    print("rerank", [d.page_content for d in best])


def test_decide_tool_tags():
    from langchain_levanto import LevantoDecideTool

    out = json.loads(
        LevantoDecideTool().invoke(
            {
                "kind": "tags",
                "instructions": "Which topics does it raise?",
                "content": "I was charged twice and the app crashes.",
                "tags": ["billing", "bug", "shipping"],
            }
        )
    )
    assert out["tags"]["billing"] > 0.9 and out["tags"]["shipping"] < 0.1
    print("decide tags", out)


def test_decide_batch():
    from langchain_levanto import LevantoDecideTool

    data = LevantoDecideTool().decide_batch(
        [
            {
                "content": "I was charged twice and the app crashes when I open settings.",
                "questions": [
                    {"kind": "yesno", "id": "refund", "instructions": "Is the customer asking for money back?"},
                    {"kind": "choice", "id": "team", "instructions": "Which team should handle this?", "options": ["billing", "shipping"]},
                    {"kind": "scale", "id": "urgency", "instructions": "How urgent is this?", "levels": ["low", "medium", "high"]},
                    {"kind": "tags", "id": "topics", "tags": ["billing", "bug", "shipping"]},
                ],
            },
            {
                "items": ["Typo on the pricing page", "Database is down for all customers"],
                "questions": [{"kind": "sort", "instructions": "Most urgent first"}],
            },
            {"image": f"data:image/png;base64,{PNG}", "questions": [{"kind": "yesno", "instructions": "Is the image red?"}]},
        ]
    )
    answers = [[a["result"]["result"] if a["ok"] else a["error"] for a in r["answers"]] for r in data["results"]]
    print("decide batch", json.dumps(answers), data["meta"]["question_count"])
    ticket, ranked, image = answers
    assert ticket[0]["answer"] == "yes"
    assert ticket[1]["chosen"] == "billing"
    assert ticket[2]["expectation"] > 1
    assert {t["id"]: t["applies"] for t in ticket[3]["tags"]} == {"billing": True, "bug": True, "shipping": False}
    assert ranked[0]["sorted"] == ["1", "0"]
    assert image[0]["answer"] == "yes"
    assert data["meta"]["question_count"] == 6
