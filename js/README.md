# @levanto/langchain

Levanto for LangChain.js: Sage decisions and extraction, and Levanto's LLMs.

```bash
npm install @levanto/langchain @langchain/core @langchain/openai
```

It reads your key from `LEVANTO_API_KEY`.

## Decisions

`LevantoDecisionModel` is a LangChain decision model. It answers `noul` (yes/no), `choice` and `score` questions about text, JSON, chat messages and images, with full probabilities.

```ts
import { LevantoDecisionModel } from '@levanto/langchain';

const sage = new LevantoDecisionModel();
const response = await sage.invoke({
  state: 'I was charged twice. Please refund the duplicate today.',
  questions: {
    refund: { type: 'noul', instructions: 'Is the customer asking for money back?' },
    team: { type: 'choice', instructions: 'Which team?', criteria: { billing: 'Charges and refunds', technical: 'Bugs and outages' } },
    urgency: { type: 'score', instructions: 'How urgent is it?', criteria: ['Can wait', 'This week', 'Today'] },
  },
});

response.nouls.refund.noul;    // 0.996
response.choices.team.choice;  // 'billing'
response.scores.urgency.score; // 1.99, from 0 to 2
```

Options: `reasoning` (`'off'`, `'auto'`, `'on'`), `grounding`, `timeout` (15 s by default, 60 s with reasoning), `maxRetries`. Box questions aren't supported.

Images go in a message as LangChain image blocks (PNG, JPEG or WebP, base64): `new HumanMessage({ content: [{ type: 'text', text: '...' }, { type: 'image', data, mimeType: 'image/png' }] })`. Sage reads one image per call, the last one. With an image, a choice takes up to 20 options and a score up to 10 levels; `reasoning` and `grounding` work on text only.

## Extraction

```ts
import { LevantoExtractTool } from '@levanto/langchain';

const invoices = new LevantoExtractTool({
  fields: { vendor: 'the company issuing the invoice', total: { type: 'money' }, due_date: { type: 'date' } },
});
(await invoices.extract(invoiceText)).values;
// { vendor: 'Nordlicht GmbH', total: { amount: 540, currency: 'EUR' }, due_date: '2026-11-21' }

// Up to 64 documents in one request, one result each:
(await invoices.extractBatch([firstText, secondText])).results[1].values;
```

It's a LangChain tool, so an agent can call it: `createAgent({ model, tools: [invoices] })`. Without `fields`, the agent picks the fields on each call. A value is `null` when the document doesn't state it. Types: `text`, `integer`, `decimal`, `money`, `date`, `time`, `datetime`, `duration`; a one-item list (`['a product billed']`) returns every mention.

## Rerank

```ts
import { Document } from '@langchain/core/documents';
import { LevantoReranker } from '@levanto/langchain';

const docs = ['Bananas are yellow.', 'Paris is the capital of France.', 'Rome is in Italy.'].map(pageContent => new Document({ pageContent }));
const best = await new LevantoReranker({ topN: 1 }).compressDocuments(docs, 'What is the capital of France?');
best[0].pageContent; // 'Paris is the capital of France.'
```

It sorts 2 to 120 documents per call, keeps `topN` (3 by default, `null` for all) and sets `metadata.rank`. Use it as the `baseCompressor` of a `ContextualCompressionRetriever`.

## Decide tool

`LevantoDecideTool` lets an agent ask Sage yes/no, choice, scale, tags and sort questions: `createAgent({ model, tools: [new LevantoDecideTool()] })`.

```ts
import { LevantoDecideTool } from '@levanto/langchain';

await new LevantoDecideTool().invoke({
  kind: 'tags',
  instructions: 'Which topics does it raise?',
  content: 'I was charged twice and the app crashes.',
  tags: ['billing', 'bug', 'shipping'],
});
// '{"tags":{"billing":1,"bug":1,"shipping":0}}'

// Many decisions in one request: per group, a content (text, image or items to sort) and its questions.
const batch = await new LevantoDecideTool().decideBatch([
  { content: ticket, questions: [{ kind: 'yesno', id: 'refund', instructions: 'Asking for money back?' }] },
  { items: ['Typo on the pricing page', 'Database down'], questions: [{ kind: 'sort', instructions: 'Most urgent first' }] },
]);
batch.results[0].answers[0].result?.result; // { answer: 'yes', probability: 0.98 }
```

## Guard and route agents

LangChain's agent middleware (`npm install langchain`) takes any decision model.

```ts
import { autoModeMiddleware, createAgent, modelRouterMiddleware } from 'langchain';

// Sage blocks risky tool calls the user didn't ask for.
const agent = createAgent({
  model,
  tools: [readFile, deleteFile],
  middleware: [autoModeMiddleware({ tools: [deleteFile], classifier: new LevantoDecisionModel() })],
});
```

`modelRouterMiddleware({ choices, instructions, classifier: new LevantoDecisionModel() })` picks a model per run. Both work on conversations with images and tool calls.

## LLMs

```ts
import { ChatLevanto } from '@levanto/langchain';

const llm = new ChatLevanto({ target: 'economy' }); // model 'auto' lets the router pick
const reply = await llm.invoke('Summarize this ticket in one sentence: ...');
reply.response_metadata.model_name; // the model that answered
```

`ChatLevanto` is `ChatOpenAI` pointed at `https://api.levanto.ai/v1`: streaming, tools and `withStructuredOutput` work as usual. It never reads `OPENAI_API_KEY`.

## Development

```bash
npm install && npm test
LEVANTO_API_KEY=... npm run test:live
```

Docs: https://docs.levanto.ai/integrations/langchain
