# langchain-levanto

Levanto for LangChain: Sage decisions and extraction, and Levanto's LLMs.

```bash
pip install langchain-levanto
```

It reads your key from `LEVANTO_API_KEY`.

## Decisions

`LevantoDecisionModel` is a LangChain decision model. It answers yes/no (`Noul`), `Choice` and `Score` questions about text, JSON, chat messages and images, with full probabilities.

```python
from langchain_core.decisions import Choice, Noul, Score
from langchain_levanto import LevantoDecisionModel

sage = LevantoDecisionModel()
response = sage.invoke({
    "state": "I was charged twice. Please refund the duplicate today.",
    "questions": {
        "refund": Noul(instructions="Is the customer asking for money back?"),
        "team": Choice(
            instructions="Which team should handle this?",
            criteria={"billing": "Charges and refunds", "technical": "Bugs and outages"},
        ),
        "urgency": Score(instructions="How urgent is it?", criteria=["Can wait", "This week", "Today"]),
    },
})

response.nouls["refund"].noul      # 0.996
response.choices["team"].choice    # "billing"
response.scores["urgency"].score   # 1.99, from 0 to 2
```

Options: `reasoning` (`"off"`, `"auto"`, `"on"`), `grounding`, `timeout` (15 s by default, 60 s with reasoning), `max_retries`. `Box` questions aren't supported.

Images go in a message as LangChain image blocks (PNG, JPEG or WebP, base64): `HumanMessage(content=[{"type": "text", "text": "..."}, {"type": "image", "base64": data, "mime_type": "image/png"}])`. Sage reads one image per call, the last one. With an image, a choice takes up to 20 options and a score up to 10 levels; `reasoning` and `grounding` work on text only.

## Extraction

```python
from langchain_levanto import LevantoExtractTool

invoices = LevantoExtractTool(fields={
    "vendor": "the company issuing the invoice",
    "total": {"type": "money"},
    "due_date": {"type": "date"},
})
invoices.extract(invoice_text)["values"]
# {"vendor": "Nordlicht GmbH", "total": {"amount": 540.0, "currency": "EUR"}, "due_date": "2026-11-21"}

# Up to 64 documents in one request, one result each:
invoices.extract_batch([first_text, second_text])["results"][1]["values"]
```

It's a LangChain tool, so an agent can call it: `create_agent(model, tools=[invoices])`. Without `fields`, the agent picks the fields on each call. A value is `None` when the document doesn't state it. Types: `text`, `integer`, `decimal`, `money`, `date`, `time`, `datetime`, `duration`; a one-item list (`["a product billed"]`) returns every mention.

## Rerank

```python
from langchain_core.documents import Document
from langchain_levanto import LevantoReranker

docs = [Document("Bananas are yellow."), Document("Paris is the capital of France."), Document("Rome is in Italy.")]
best = LevantoReranker(top_n=1).compress_documents(docs, "What is the capital of France?")
best[0].page_content  # "Paris is the capital of France."
```

It sorts 2 to 120 documents per call, keeps `top_n` (3 by default, `None` for all) and sets `metadata["rank"]`. Use it as the `base_compressor` of a `ContextualCompressionRetriever`.

## Decide tool

`LevantoDecideTool` lets an agent ask Sage yes/no, choice, scale, tags and sort questions: `create_agent(model, tools=[LevantoDecideTool()])`.

```python
from langchain_levanto import LevantoDecideTool

LevantoDecideTool().invoke({
    "kind": "tags",
    "instructions": "Which topics does it raise?",
    "content": "I was charged twice and the app crashes.",
    "tags": ["billing", "bug", "shipping"],
})
# '{"tags": {"billing": 1.0, "bug": 1.0, "shipping": 0.0}}'

# Many decisions in one request: per group, a content (text, image or items to sort) and its questions.
LevantoDecideTool().decide_batch([
    {"content": ticket, "questions": [{"kind": "yesno", "id": "refund", "instructions": "Asking for money back?"}]},
    {"items": ["Typo on the pricing page", "Database down"], "questions": [{"kind": "sort", "instructions": "Most urgent first"}]},
])["results"][0]["answers"][0]["result"]["result"]
# {"answer": "yes", "probability": 0.98}
```

## Guard and route agents

LangChain's agent middleware (`pip install langchain`) takes any decision model.

```python
from langchain.agents import create_agent
from langchain.agents.middleware import AutoModeMiddleware

# Sage blocks risky tool calls the user didn't ask for.
agent = create_agent(
    model,
    tools=[read_file, delete_file],
    middleware=[AutoModeMiddleware(tools=[delete_file], classifier=LevantoDecisionModel())],
)
```

`ModelRouterMiddleware(choices=..., instructions=..., classifier=LevantoDecisionModel())` picks a model per run. Both work on conversations with images and tool calls.

## LLMs

```python
from langchain_levanto import ChatLevanto

llm = ChatLevanto(target="economy")   # model="auto" lets the router pick
reply = llm.invoke("Summarize this ticket in one sentence: ...")
reply.response_metadata["model_name"]  # the model that answered
```

`ChatLevanto` is `ChatOpenAI` pointed at `https://api.levanto.ai/v1`: streaming, tools and `with_structured_output` work as usual. It never reads `OPENAI_API_KEY`.

## Development

```bash
uv venv && uv pip install -e . --group test
pytest tests/unit_tests
LEVANTO_API_KEY=... pytest -m live tests/integration_tests
```

Docs: https://docs.levanto.ai/integrations/langchain
