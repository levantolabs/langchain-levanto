# @levanto/langchain

Levanto for LangChain.js: Sage decisions and extraction, and Levanto's LLMs.

```bash
npm install @levanto/langchain @langchain/core @langchain/openai
```

It reads your key from `LEVANTO_API_KEY`.

## Decisions

`LevantoDecisionModel` is a LangChain decision model. It answers `noul` (yes/no), `choice` and `score` questions about text, JSON or chat messages, with full probabilities.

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

Options: `reasoning` (`'off'`, `'auto'`, `'on'`), `grounding`, `timeout` (15 s by default, 60 s with reasoning), `maxRetries`. Box questions and images aren't supported; for images, call [`POST /decide`](https://docs.levanto.ai/decision-model/quickstart).

## Extraction

```ts
import { LevantoExtractTool } from '@levanto/langchain';

const invoices = new LevantoExtractTool({
  fields: { vendor: 'the company issuing the invoice', total: { type: 'money' }, due_date: { type: 'date' } },
});
(await invoices.extract(invoiceText)).values;
// { vendor: 'Nordlicht GmbH', total: { amount: 540, currency: 'EUR' }, due_date: '2026-11-21' }
```

It's a LangChain tool, so an agent can call it: `createAgent({ model, tools: [invoices] })`. Without `fields`, the agent picks the fields on each call. A value is `null` when the document doesn't state it. Types: `text`, `integer`, `decimal`, `money`, `date`, `time`, `duration`; a one-item list (`['a product billed']`) returns every mention.

## Guard and route agents

```ts
import { autoModeMiddleware, createAgent, modelRouterMiddleware } from 'langchain';

// Sage blocks risky tool calls the user didn't ask for.
const agent = createAgent({
  model,
  tools: [readFile, deleteFile],
  middleware: [autoModeMiddleware({ tools: [deleteFile], classifier: new LevantoDecisionModel() })],
});
```

`modelRouterMiddleware({ choices, instructions, classifier: new LevantoDecisionModel() })` picks a model per run.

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
