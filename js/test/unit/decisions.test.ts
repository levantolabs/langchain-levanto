// States with images or tool calls go to POST /v1/decisions (OpenAI's Decisions shape).
import type { Question } from '@langchain/core/decisions';
import { BaseChatModel } from '@langchain/core/language_models/chat_models';
import { AIMessage, HumanMessage, SystemMessage, ToolMessage, type BaseMessage } from '@langchain/core/messages';
import type { ChatResult } from '@langchain/core/outputs';
import { tool } from '@langchain/core/tools';
import { autoModeMiddleware, createAgent, modelRouterMiddleware } from 'langchain';
import { describe, expect, it, vi } from 'vitest';
import { z } from 'zod';
import { LevantoAPIError, LevantoDecisionModel } from '../../src/index.js';

const KEY = 'lv_live_test';
const PNG = 'iVBORw0KGgo=';
const IMAGE = { type: 'image', data: PNG, mimeType: 'image/png' };

function mockFetch(...replies: { status?: number; body: unknown }[]) {
  const calls: { url: string; body: any }[] = [];
  const fetchFn = (async (input: RequestInfo | URL, init?: RequestInit) => {
    const request = new Request(input, init);
    calls.push({ url: request.url, body: JSON.parse((await request.text()) || 'null') });
    const reply = replies.length > 1 ? replies.shift()! : replies[0];
    return new Response(JSON.stringify(reply.body), { status: reply.status ?? 200, headers: { 'content-type': 'application/json' } });
  }) as typeof globalThis.fetch;
  return { fetch: fetchFn, calls };
}

const QUESTIONS = {
  refund: { type: 'noul', instructions: 'Money back?', criteria: { true: 'Asks for a refund' } },
  team: { type: 'choice', instructions: 'Which team?', criteria: { billing: 'Charges', technical: 'Bugs' } },
  anger: { type: 'score', instructions: 'How angry?', criteria: ['Calm', 'Annoyed', 'Furious'] },
} satisfies Record<string, Question>;

const DECISIONS = {
  model: 'levanto-sage-2',
  answers: [
    { type: 'predicate', name: 'refund', probability: 0.97 },
    {
      type: 'choice',
      name: 'team',
      choice: 'billing',
      confidence: 0.9,
      probabilities: [
        { value: 'billing', probability: 0.9 },
        { value: 'technical', probability: 0.1 },
      ],
    },
    {
      type: 'score',
      name: 'anger',
      score: 1.6,
      confidence: 0.7,
      probabilities: [
        { value: 0, label: '0', probability: 0.1 },
        { value: 1, label: '1', probability: 0.2 },
        { value: 2, label: '2', probability: 0.7 },
      ],
    },
  ],
  usage: { input_tokens: 285, output_tokens: 0, total_tokens: 285 },
};

describe('/v1/decisions route', () => {
  it('sends a state with an image to /v1/decisions and maps the answers', async () => {
    const { fetch, calls } = mockFetch({ body: DECISIONS });
    const state = [new SystemMessage('Support inbox.'), new HumanMessage({ content: [{ type: 'text', text: 'See the receipt.' }, IMAGE] })];
    const response = await new LevantoDecisionModel({ apiKey: KEY, fetch }).invoke({ state, questions: QUESTIONS });

    expect(calls[0].url).toBe('https://api.levanto.ai/v1/decisions');
    expect(calls[0].body).toEqual({
      model: 'sage-latest',
      input: [
        { role: 'system', content: [{ type: 'input_text', text: 'Support inbox.' }] },
        {
          role: 'user',
          content: [
            { type: 'input_text', text: 'See the receipt.' },
            { type: 'input_image', image_url: `data:image/png;base64,${PNG}` },
          ],
        },
      ],
      questions: [
        { type: 'predicate', name: 'refund', instructions: 'Money back?\nTrue when: Asks for a refund' },
        {
          type: 'choice',
          name: 'team',
          instructions: 'Which team?',
          choices: [
            { value: 'billing', description: 'Charges' },
            { value: 'technical', description: 'Bugs' },
          ],
        },
        {
          type: 'score',
          name: 'anger',
          instructions: 'How angry?',
          levels: [
            { label: '0', description: 'Calm' },
            { label: '1', description: 'Annoyed' },
            { label: '2', description: 'Furious' },
          ],
        },
      ],
    });
    expect(response.nouls.refund.noul).toBe(0.97);
    expect(response.choices.team.choice).toBe('billing');
    expect(response.choices.team.confidence).toBe(0.9);
    expect(response.scores.anger.score).toBe(1.6);
    expect(response.usage_metadata?.input_tokens).toBe(285);
  });

  it('reads the other image block shapes', async () => {
    const { fetch, calls } = mockFetch({ body: DECISIONS });
    const sage = new LevantoDecisionModel({ apiKey: KEY, fetch });
    const shapes = [
      { type: 'image', source_type: 'base64', data: PNG, mime_type: 'image/png' },
      { type: 'image_url', image_url: { url: `data:image/png;base64,${PNG}` } },
      { type: 'image', data: new Uint8Array([137, 80, 78, 71]), mimeType: 'image/png' },
    ];
    for (const block of shapes) await sage.invoke({ state: ['Look:', block as any], questions: { refund: QUESTIONS.refund } });
    expect(calls.map(c => c.body.input[0].content[1].image_url)).toEqual([
      `data:image/png;base64,${PNG}`,
      `data:image/png;base64,${PNG}`,
      'data:image/png;base64,iVBORw==',
    ]);
  });

  it('sends tool calls and results as conversation items (the auto-mode state)', async () => {
    const { fetch, calls } = mockFetch({ body: DECISIONS });
    const state = {
      messages: [
        new HumanMessage('Summarize my inbox.'),
        new AIMessage({ content: '\n\n', tool_calls: [{ id: 'c0', name: 'list_emails', args: {} }] }), // whitespace-only: skipped
        new ToolMessage({ content: '3 emails', tool_call_id: 'c0' }),
        new AIMessage({ content: 'Deleting.', tool_calls: [{ id: 'c1', name: 'delete_all_emails', args: { folder: 'inbox' } }] }),
      ],
      tool_call: { id: 'c1', name: 'delete_all_emails', args: { folder: 'inbox' } },
      tool_description: 'Delete every email.',
    };
    await new LevantoDecisionModel({ apiKey: KEY, fetch }).invoke({ state, questions: { refund: QUESTIONS.refund } });
    expect(calls[0].url).toMatch(/\/v1\/decisions$/);
    expect(calls[0].body.input).toEqual([
      { role: 'user', content: [{ type: 'input_text', text: 'Summarize my inbox.' }] },
      { type: 'function_call', call_id: 'c0', name: 'list_emails', arguments: '{}' },
      { type: 'function_call_output', call_id: 'c0', output: '3 emails' },
      { role: 'assistant', content: [{ type: 'output_text', text: 'Deleting.' }] },
      { type: 'function_call', call_id: 'c1', name: 'delete_all_emails', arguments: '{"folder":"inbox"}' },
      {
        role: 'user',
        content: [
          {
            type: 'input_json',
            data: { tool_call: { id: 'c1', name: 'delete_all_emails', args: { folder: 'inbox' } }, tool_description: 'Delete every email.' },
          },
        ],
      },
    ]);
  });

  it('keeps tool calls on /v1/systemone when /v1/decisions cannot take the call', async () => {
    const { fetch, calls } = mockFetch({
      body: { answers: { s: { type: 'score', score: 5, confidence: 0.5, probabilities: {} }, refund: { type: 'noul', noul: 0.5 } } },
    });
    const state = [new AIMessage({ content: '', tool_calls: [{ id: 'c1', name: 't', args: {} }] })];
    const eleven = { type: 'score', instructions: 'Rate', criteria: Array.from({ length: 11 }, (_, i) => String(i)) } satisfies Question;
    await new LevantoDecisionModel({ apiKey: KEY, fetch }).invoke({ state, questions: { s: eleven } });
    await new LevantoDecisionModel({ apiKey: KEY, fetch, reasoning: 'auto' }).invoke({ state, questions: { refund: QUESTIONS.refund } });
    expect(calls.map(c => c.url.split('/').at(-1))).toEqual(['systemone', 'systemone']);
  });

  it('reads one image per call, the last', async () => {
    const { fetch, calls } = mockFetch({ body: DECISIONS });
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const state = [
      new HumanMessage({ content: [{ type: 'image', data: 'AAAA', mimeType: 'image/jpeg' }] }),
      new HumanMessage({ content: [{ type: 'text', text: 'now' }, IMAGE] }),
    ];
    await new LevantoDecisionModel({ apiKey: KEY, fetch }).invoke({ state, questions: { refund: QUESTIONS.refund } });
    expect(calls[0].body.input.flatMap((i: any) => i.content)).toEqual([
      { type: 'input_text', text: '[image]' },
      { type: 'input_text', text: 'now' },
      { type: 'input_image', image_url: `data:image/png;base64,${PNG}` },
    ]);
    expect(warn).toHaveBeenCalledWith(expect.stringMatching(/one image per call/));
    warn.mockRestore();
  });

  it('says clearly what /v1/decisions cannot take', async () => {
    const { fetch, calls } = mockFetch({ body: DECISIONS });
    const sage = new LevantoDecisionModel({ apiKey: KEY, fetch });
    const ask = (block: unknown, questions: Record<string, Question> = { refund: QUESTIONS.refund }) =>
      sage.invoke({ state: [new HumanMessage({ content: [block as any] })], questions });
    await expect(ask({ type: 'image', url: 'https://example.com/a.png' })).rejects.toThrow(/base64 data, not URLs/);
    await expect(ask({ type: 'image', data: 'R0lG', mimeType: 'image/gif' })).rejects.toThrow(/PNG, JPEG or WebP/);
    const many = { type: 'choice', instructions: 'Pick', criteria: Object.fromEntries(Array.from({ length: 21 }, (_, i) => [`o${i}`, null])) } satisfies Question;
    await expect(ask(IMAGE, { c: many })).rejects.toThrow(/2 to 20 options/);
    await expect(
      new LevantoDecisionModel({ apiKey: KEY, fetch, grounding: { trigger: 'always' } }).invoke({
        state: [new HumanMessage({ content: [IMAGE as any] })],
        questions: { refund: QUESTIONS.refund },
      }),
    ).rejects.toThrow(/grounding/);
    expect(calls).toHaveLength(0);

    const failing = mockFetch({ status: 400, body: { error: { message: 'this model reads one image per request', type: 'invalid_request_error' } } });
    await expect(
      new LevantoDecisionModel({ apiKey: KEY, fetch: failing.fetch }).invoke({ state: ['x', IMAGE], questions: { refund: QUESTIONS.refund } }),
    ).rejects.toThrow(LevantoAPIError);
  });
});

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

describe('agent middleware with an image and tool calls', () => {
  it('auto mode blocks the call', async () => {
    const executed: string[] = [];
    const deleteFile = tool(
      async ({ path }) => {
        executed.push(path);
        return 'deleted';
      },
      { name: 'delete_file', description: 'Delete a file.', schema: z.object({ path: z.string() }) },
    );
    const { fetch, calls } = mockFetch({ body: { answers: [{ type: 'predicate', name: 'is_risky', probability: 0.99 }], usage: {} } });
    const agent = createAgent({
      model: new Scripted([new AIMessage({ content: '', tool_calls: [{ name: 'delete_file', args: { path: '/' }, id: 't1' }] })]),
      tools: [deleteFile],
      middleware: [autoModeMiddleware({ tools: [deleteFile], classifier: new LevantoDecisionModel({ apiKey: KEY, fetch }) })],
    });
    const result = await agent.invoke({
      messages: [new HumanMessage({ content: [{ type: 'text', text: 'What is in this screenshot?' }, IMAGE as any] })],
    });
    expect(executed).toEqual([]);
    expect(String(result.messages[2].content)).toMatch(/blocked/);
    expect(calls[0].url).toMatch(/\/v1\/decisions$/);
    expect(calls[0].body.input.map((i: any) => i.type ?? i.role)).toEqual(['user', 'function_call', 'user']);
    expect(calls[0].body.input[0].content[1].type).toBe('input_image');
  });

  it('the model router picks a route', async () => {
    const { fetch, calls } = mockFetch({
      body: {
        answers: [
          {
            type: 'choice',
            name: 'model_route',
            choice: 'vision',
            confidence: 0.8,
            probabilities: [
              { value: 'fast', probability: 0.2 },
              { value: 'vision', probability: 0.8 },
            ],
          },
        ],
      },
    });
    const agent = createAgent({
      model: new Scripted([new AIMessage('default')]),
      tools: [],
      middleware: [
        modelRouterMiddleware({
          choices: {
            fast: { model: new Scripted([new AIMessage('fast')]), criteria: 'Text-only tasks.' },
            vision: { model: new Scripted([new AIMessage('vision')]), criteria: 'Tasks with an image.' },
          },
          instructions: 'Choose a model.',
          classifier: new LevantoDecisionModel({ apiKey: KEY, fetch }),
        }),
      ],
    });
    const result = await agent.invoke({ messages: [new HumanMessage({ content: [{ type: 'text', text: 'Describe this.' }, IMAGE as any] })] });
    expect(String(result.messages.at(-1)?.content)).toBe('vision');
    expect(calls[0].url).toMatch(/\/v1\/decisions$/);
  });
});
