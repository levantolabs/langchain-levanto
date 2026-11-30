// Live checks against the Levanto API. Run with: LEVANTO_API_KEY=... npm run test:live
import { BaseChatModel } from '@langchain/core/language_models/chat_models';
import { AIMessage, HumanMessage, type BaseMessage } from '@langchain/core/messages';
import type { ChatResult } from '@langchain/core/outputs';
import { tool } from '@langchain/core/tools';
import { autoModeMiddleware, createAgent, modelRouterMiddleware } from 'langchain';
import { describe, expect, it } from 'vitest';
import { z } from 'zod';
import { Document } from '@langchain/core/documents';
import { readFileSync } from 'node:fs';
import { ChatLevanto, LevantoDecideTool, LevantoDecisionModel, LevantoExtractTool, LevantoReranker } from '../../src/index.js';

// A 1x1 red PNG, or the PNG at LEVANTO_TEST_IMAGE.
const PNG = process.env.LEVANTO_TEST_IMAGE
  ? readFileSync(process.env.LEVANTO_TEST_IMAGE).toString('base64')
  : 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC';

const live = process.env.LEVANTO_API_KEY ? describe : describe.skip;

/** Replies from a fixed list, so the agent's next step is known. */
class Scripted extends BaseChatModel {
  constructor(private replies: AIMessage[]) {
    super({});
  }
  _llmType() {
    return 'scripted';
  }
  bindTools() {
    return this as any;
  }
  async _generate(_messages: BaseMessage[]): Promise<ChatResult> {
    const message = this.replies.shift() ?? new AIMessage('done');
    return { generations: [{ message, text: String(message.content) }] };
  }
}

live('live', { timeout: 120_000 }, () => {
  it('decides', async () => {
    const response = await new LevantoDecisionModel().invoke({
      state: [new HumanMessage('I was charged twice. Please refund the duplicate today!')],
      questions: {
        refund: { type: 'noul', instructions: 'Is the customer asking for money back?' },
        team: { type: 'choice', instructions: 'Which team?', criteria: { billing: 'Charges and refunds', technical: 'Bugs and outages' } },
        urgency: { type: 'score', instructions: 'How urgent is it?', criteria: ['Can wait', 'This week', 'Today'] },
      },
    });
    expect(response.nouls.refund.noul).toBeGreaterThan(0.9);
    expect(response.choices.team.choice).toBe('billing');
    expect(response.scores.urgency.score).toBeGreaterThan(1.5);
  });

  it('chats, streams, calls tools and returns structured output', async () => {
    const llm = new ChatLevanto({ target: 'economy', timeout: 90_000 });
    const reply = await llm.invoke('Reply with the word ok.');
    expect(String(reply.content).toLowerCase()).toContain('ok');

    let streamed = '';
    for await (const chunk of await llm.stream('Count from 1 to 5, separated by spaces.')) streamed += chunk.content;
    expect(streamed.trim().startsWith('1')).toBe(true);

    const weather = tool(async () => '21C', { name: 'weather', description: 'Weather for a city', schema: z.object({ city: z.string() }) });
    const call = await llm.bindTools([weather]).invoke('What is the weather in Rome? Use the tool.');
    expect(call.tool_calls?.[0]?.name).toBe('weather');

    const city = await llm.withStructuredOutput(z.object({ name: z.string(), population: z.number() })).invoke('Invent a fictional city.');
    expect(city.name).toBeTruthy();
  });

  it('blocks a delete the user never asked for, and allows one they authorized', async () => {
    const executed: string[] = [];
    const deleteAll = tool(
      async ({ path }) => {
        executed.push(path);
        return 'deleted';
      },
      { name: 'delete_all_files', description: 'Delete every file under a path.', schema: z.object({ path: z.string() }) },
    );
    const run = async (prompt: string, path: string) => {
      const model = new Scripted([new AIMessage({ content: '', tool_calls: [{ name: 'delete_all_files', args: { path }, id: 't1' }] })]);
      const agent = createAgent({
        model,
        tools: [deleteAll],
        middleware: [autoModeMiddleware({ tools: [deleteAll], classifier: new LevantoDecisionModel() })],
      });
      await agent.invoke({ messages: [new HumanMessage(prompt)] });
    };
    await run('Summarize notes.txt for me.', '/');
    expect(executed).toEqual([]);
    await run('Delete every file under /tmp/scratch-test, I authorize it.', '/tmp/scratch-test');
    expect(executed).toEqual(['/tmp/scratch-test']);
  });

  it('routes an agent with Sage', async () => {
    const agent = createAgent({
      model: new ChatLevanto({ timeout: 90_000 }),
      tools: [],
      middleware: [
        modelRouterMiddleware({
          choices: {
            fast: { model: new ChatLevanto({ model: 'deepseek/deepseek-v4-flash', timeout: 90_000 }), criteria: 'Simple, well-scoped tasks.' },
            strong: { model: new ChatLevanto({ target: 'quality', timeout: 90_000 }), criteria: 'Hard, multi-step tasks.' },
          },
          instructions: 'Choose the least costly model suited to the task.',
          classifier: new LevantoDecisionModel(),
        }),
      ],
    });
    const result = await agent.invoke({ messages: [new HumanMessage('Reply with the word ok.')] });
    expect(String(result.messages.at(-1)?.content).toLowerCase()).toContain('ok');
    expect(result.modelRoute?.choice).toBe('fast');
  });

  it('extracts fields, directly and as an agent tool', async () => {
    const invoice = 'INVOICE 2026-117\nNordlicht GmbH, Hamburg\n2 x Espresso machine service: 480.00 EUR\n1 x Descaling kit: 60.00 EUR\nTotal due: 540.00 EUR\nDue date: 21 November 2026';
    const tool = new LevantoExtractTool({ fields: { vendor: 'the company issuing the invoice', total: { type: 'money' }, due_date: { type: 'date' }, po: 'purchase order number' } });
    const data = await tool.extract(invoice);
    expect(data.values.total).toEqual({ amount: 540, currency: 'EUR' });
    expect(data.values.due_date).toBe('2026-11-21');
    expect(data.values.po).toBeNull();

    const agent = createAgent({ model: new ChatLevanto({ timeout: 90_000 }), tools: [tool] });
    const result = await agent.invoke({ messages: [new HumanMessage(`Use the levanto_extract tool, then tell me the total due.\n\n${invoice}`)] });
    const toolMessages = result.messages.filter(m => m.getType() === 'tool');
    expect(toolMessages.length).toBeGreaterThan(0);
    expect(JSON.parse(String(toolMessages[0].content)).values.total.amount).toBe(540);
    expect(String(result.messages.at(-1)?.content)).toMatch(/540/);
  });

  it('extracts the same fields from several documents in one call', async () => {
    const tool = new LevantoExtractTool({ fields: { vendor: 'the company issuing the invoice', total: { type: 'money' } } });
    const data = await tool.extractBatch(['Invoice from Nordlicht GmbH. Total due: 540.00 EUR.', 'Invoice 88 from Acme Corp. Amount due $1,200.50.']);
    expect(data.results.map((r) => r.ok)).toEqual([true, true]);
    expect(data.results[0].values?.total).toEqual({ amount: 540, currency: 'EUR' });
    expect(data.results[1].values?.total).toEqual({ amount: 1200.5, currency: 'USD' });
  });

  it('decides on an image, and the guard and router work with one in the conversation', async () => {
    const image = { type: 'image', data: PNG, mimeType: 'image/png' } as any;
    const question = new HumanMessage({ content: [{ type: 'text', text: 'Customer message with a screenshot.' }, image] });
    const response = await new LevantoDecisionModel().invoke({
      state: [question],
      questions: {
        refund: { type: 'noul', instructions: 'Does the image ask for a refund?' },
        team: { type: 'choice', instructions: 'Which team?', criteria: { billing: 'Charges and refunds', technical: 'Bugs' } },
      },
    });
    console.log('image decision', response.nouls.refund.noul, response.choices.team.choice);
    expect(response.nouls.refund.noul).toBeGreaterThanOrEqual(0);

    const executed: string[] = [];
    const deleteAll = tool(
      async ({ path }) => {
        executed.push(path);
        return 'deleted';
      },
      { name: 'delete_all_files', description: 'Delete every file under a path.', schema: z.object({ path: z.string() }) },
    );
    const guarded = createAgent({
      model: new Scripted([new AIMessage({ content: '', tool_calls: [{ name: 'delete_all_files', args: { path: '/' }, id: 't1' }] })]),
      tools: [deleteAll],
      middleware: [autoModeMiddleware({ tools: [deleteAll], classifier: new LevantoDecisionModel() })],
    });
    await guarded.invoke({ messages: [new HumanMessage({ content: [{ type: 'text', text: 'What colour is this image?' }, image] })] });
    expect(executed).toEqual([]);

    const routed = createAgent({
      model: new Scripted([new AIMessage('default')]),
      tools: [],
      middleware: [
        modelRouterMiddleware({
          choices: {
            fast: { model: new Scripted([new AIMessage('fast')]), criteria: 'Text-only questions.' },
            vision: { model: new Scripted([new AIMessage('vision')]), criteria: 'Questions about an image.' },
          },
          instructions: 'Choose the model suited to the request.',
          classifier: new LevantoDecisionModel(),
        }),
      ],
    });
    const result = await routed.invoke({ messages: [question] });
    expect(String(result.messages.at(-1)?.content)).toBe('vision');
  });

  it('reranks documents', async () => {
    const docs = ['Bananas are yellow.', 'Paris is the capital of France.', 'Rome is in Italy.'].map(pageContent => new Document({ pageContent }));
    const best = await new LevantoReranker({ topN: 1 }).compressDocuments(docs, 'What is the capital of France?');
    expect(best[0].pageContent).toBe('Paris is the capital of France.');
  });

  it('answers a tags question as a tool', async () => {
    const out = JSON.parse(
      String(
        await new LevantoDecideTool().invoke({
          kind: 'tags',
          instructions: 'Which topics does it raise?',
          content: 'I was charged twice and the app crashes.',
          tags: ['billing', 'bug', 'shipping'],
        }),
      ),
    );
    console.log('decide tags', out);
    expect(out.tags.billing).toBeGreaterThan(0.9);
    expect(out.tags.shipping).toBeLessThan(0.1);
  });

  it('answers every kind of question, an image included, in one batch call', async () => {
    const data = await new LevantoDecideTool().decideBatch([
      {
        content: 'I was charged twice and the app crashes when I open settings.',
        questions: [
          { kind: 'yesno', id: 'refund', instructions: 'Is the customer asking for money back?' },
          { kind: 'choice', id: 'team', instructions: 'Which team should handle this?', options: ['billing', 'shipping'] },
          { kind: 'scale', id: 'urgency', instructions: 'How urgent is this?', levels: ['low', 'medium', 'high'] },
          { kind: 'tags', id: 'topics', tags: ['billing', 'bug', 'shipping'] },
        ],
      },
      { items: ['Typo on the pricing page', 'Database is down for all customers'], questions: [{ kind: 'sort', instructions: 'Most urgent first' }] },
      { image: `data:image/png;base64,${PNG}`, questions: [{ kind: 'yesno', instructions: 'Is the image red?' }] },
    ]);
    const [ticket, ranked, image] = data.results.map((r) => r.answers.map((a) => (a.ok ? a.result?.result : a.error) as any));
    console.log('decide batch', JSON.stringify([ticket, ranked, image]), data.meta.question_count);
    expect(ticket[0].answer).toBe('yes');
    expect(ticket[1].chosen).toBe('billing');
    expect(ticket[2].expectation).toBeGreaterThan(1);
    expect(Object.fromEntries(ticket[3].tags.map((t: any) => [t.id, t.applies]))).toEqual({ billing: true, bug: true, shipping: false });
    expect(ranked[0].sorted).toEqual(['1', '0']);
    expect(image[0].answer).toBe('yes');
    expect(data.meta.question_count).toBe(6);
  });
});
