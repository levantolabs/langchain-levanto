import type { Question } from '@langchain/core/decisions';
import { AIMessage, HumanMessage } from '@langchain/core/messages';
import { afterEach, describe, expect, it } from 'vitest';
import { z } from 'zod';
import { ChatLevanto, LevantoAPIError, LevantoDecisionModel, LevantoExtractTool } from '../../src/index.js';

const KEY = 'lv_live_test';

type Reply = { status?: number; body: unknown; headers?: Record<string, string> } | Error;

function mockFetch(...replies: Reply[]) {
  const calls: { url: string; headers: Headers; body: any }[] = [];
  const fetchFn = (async (input: RequestInfo | URL, init?: RequestInit) => {
    const request = new Request(input, init);
    calls.push({ url: request.url, headers: request.headers, body: JSON.parse((await request.text()) || 'null') });
    const reply = replies.length > 1 ? replies.shift()! : replies[0];
    if (reply instanceof Error) throw reply;
    return new Response(JSON.stringify(reply.body), {
      status: reply.status ?? 200,
      headers: { 'content-type': 'application/json', ...reply.headers },
    });
  }) as typeof globalThis.fetch;
  return { fetch: fetchFn, calls };
}

const ANSWERS = {
  model: 'levanto-sage-2',
  answers: {
    refund: { type: 'noul', noul: 0.997, confidence: 0.997 },
    team: { type: 'choice', choice: 'billing', probabilities: { billing: 0.95, technical: 0.05 } },
    anger: {
      type: 'score',
      score: 1.69,
      confidence: 0.7,
      legend: { '0': 'Calm', '1': 'Annoyed', '2': 'Furious' },
      probabilities: { '0': 0.01, '1': 0.29, '2': 0.7 },
    },
  },
  usage: { input_tokens: 239, output_tokens: 0 },
};

const QUESTIONS = {
  refund: { type: 'noul', instructions: 'Money back?', criteria: { true: 'Asks for a refund' } },
  team: { type: 'choice', instructions: 'Which team?', criteria: { billing: 'Charges', technical: 'Bugs' } },
  anger: { type: 'score', instructions: 'How angry?', criteria: ['Calm', 'Annoyed', 'Furious'] },
} satisfies Record<string, Question>;

afterEach(() => {
  delete process.env.LEVANTO_API_KEY;
  delete process.env.LEVANTO_BASE_URL;
  delete process.env.OPENAI_API_KEY;
  delete process.env.OPENAI_BASE_URL;
});

describe('LevantoDecisionModel', () => {
  it('maps the request and the answers', async () => {
    const { fetch, calls } = mockFetch({ body: ANSWERS, headers: { 'x-request-id': 'req_1' } });
    const sage = new LevantoDecisionModel({ apiKey: KEY, fetch, reasoning: 'auto' });
    const response = await sage.invoke({
      state: [new HumanMessage('I was charged twice, refund me!'), new AIMessage('Let me check.')],
      questions: QUESTIONS,
    });

    expect(calls[0].url).toBe('https://api.levanto.ai/v1/systemone');
    expect(calls[0].headers.get('authorization')).toBe(`Bearer ${KEY}`);
    expect(calls[0].body.state).toEqual([
      { role: 'user', content: 'I was charged twice, refund me!' },
      { role: 'assistant', content: 'Let me check.' },
    ]);
    expect(calls[0].body.questions.refund).toEqual(QUESTIONS.refund);
    expect(calls[0].body.provider).toEqual({ options: { levanto: { reasoning: 'auto' } } });

    expect(response.model).toBe('levanto-sage-2');
    expect(response.requestId).toBe('req_1');
    expect(response.nouls.refund.noul).toBe(0.997);
    expect(response.choices.team.choice).toBe('billing');
    expect(response.choices.team.confidence).toBe(0.95); // filled from the top probability
    expect(response.scores.anger.legend['2']).toBe('Furious');
    expect(response.usage_metadata?.total_tokens).toBe(239);
  });

  it('retries 503 and dropped connections, not 422', async () => {
    let m = mockFetch({ status: 503, body: { detail: 'busy' } }, { body: ANSWERS });
    let sage = new LevantoDecisionModel({ apiKey: KEY, fetch: m.fetch });
    await sage.invoke({ state: 'x', questions: { refund: QUESTIONS.refund } });
    expect(m.calls).toHaveLength(2);

    m = mockFetch(new TypeError('fetch failed'), { body: ANSWERS });
    sage = new LevantoDecisionModel({ apiKey: KEY, fetch: m.fetch });
    await sage.invoke({ state: 'x', questions: { refund: QUESTIONS.refund } });
    expect(m.calls).toHaveLength(2);

    m = mockFetch({ status: 422, body: { detail: [{ msg: "score levels can't be null" }] } });
    sage = new LevantoDecisionModel({ apiKey: KEY, fetch: m.fetch });
    const error = await sage.invoke({ state: 'x', questions: { refund: QUESTIONS.refund } }).catch(e => e);
    expect(error).toBeInstanceOf(LevantoAPIError);
    expect(error.message).toMatch(/422: score levels can't be null/);
    expect(m.calls).toHaveLength(1);
  });

  it('rejects box questions and missing answers', async () => {
    const { fetch, calls } = mockFetch({ body: ANSWERS });
    const sage = new LevantoDecisionModel({ apiKey: KEY, fetch });
    await expect(sage.invoke({ state: 'x', questions: { where: { type: 'box', instructions: 'Logo' } } })).rejects.toThrow(/box/);
    expect(calls).toHaveLength(0);
    await expect(sage.invoke({ state: 'x', questions: { other: QUESTIONS.refund } })).rejects.toThrow(/no answer/);
  });

  it('reads the key and base URL from the environment, and keeps the key out of JSON', async () => {
    process.env.LEVANTO_API_KEY = 'lv_live_env';
    process.env.LEVANTO_BASE_URL = 'https://example.test/';
    const { fetch, calls } = mockFetch({ body: ANSWERS });
    const sage = new LevantoDecisionModel({ fetch });
    await sage.invoke({ state: 'x', questions: { refund: QUESTIONS.refund } });
    expect(calls[0].headers.get('authorization')).toBe('Bearer lv_live_env');
    expect(calls[0].url).toBe('https://example.test/v1/systemone');
    expect(JSON.stringify(sage)).not.toContain('lv_live_env');
    delete process.env.LEVANTO_API_KEY;
    expect(() => new LevantoDecisionModel()).toThrow(/LEVANTO_API_KEY/);
  });
});

const COMPLETION = {
  id: 'c1',
  object: 'chat.completion',
  created: 1764000000,
  model: 'deepseek/deepseek-v4-flash',
  choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }],
  usage: { prompt_tokens: 10, completion_tokens: 1, total_tokens: 11 },
};

describe('ChatLevanto', () => {
  it('calls /v1/chat/completions with the key and router fields', async () => {
    const { fetch, calls } = mockFetch({ body: COMPLETION });
    const llm = new ChatLevanto({ apiKey: KEY, target: 'economy', routing: { cost_quality_tradeoff: 3 }, configuration: { fetch } });
    const reply = await llm.invoke('Reply with ok.');
    expect(calls[0].url).toBe('https://api.levanto.ai/v1/chat/completions');
    expect(calls[0].headers.get('authorization')).toBe(`Bearer ${KEY}`);
    expect(calls[0].body).toMatchObject({ model: 'auto', target: 'economy', routing: { cost_quality_tradeoff: 3 } });
    expect(reply.content).toBe('ok');
    expect(reply.response_metadata.model_name).toBe('deepseek/deepseek-v4-flash');
    expect(llm.getLsParams({} as never).ls_provider).toBe('levanto');
  });

  it('never uses OPENAI_API_KEY or OPENAI_BASE_URL', async () => {
    process.env.OPENAI_API_KEY = 'sk-openai';
    process.env.OPENAI_BASE_URL = 'https://openai.example/v1';
    expect(() => new ChatLevanto()).toThrow(/LEVANTO_API_KEY/);
    process.env.LEVANTO_API_KEY = 'lv_live_env';
    process.env.LEVANTO_BASE_URL = 'https://example.test';
    const { fetch, calls } = mockFetch({ body: COMPLETION });
    await new ChatLevanto({ configuration: { fetch } }).invoke('x');
    expect(calls[0].headers.get('authorization')).toBe('Bearer lv_live_env');
    expect(calls[0].url).toBe('https://example.test/v1/chat/completions');
  });

  it('sends a JSON schema for structured output', async () => {
    const body = { ...COMPLETION, choices: [{ ...COMPLETION.choices[0], message: { role: 'assistant', content: '{"name":"Rome"}' } }] };
    const { fetch, calls } = mockFetch({ body });
    const llm = new ChatLevanto({ apiKey: KEY, model: 'deepseek/deepseek-v4-flash', configuration: { fetch } });
    const city = await llm.withStructuredOutput(z.object({ name: z.string() }), { method: 'jsonSchema' }).invoke('A city.');
    expect(calls[0].body.response_format.type).toBe('json_schema');
    expect(city).toEqual({ name: 'Rome' });
  });
});

const EXTRACTED = {
  values: { total: { amount: 540, currency: 'EUR' }, products: ['Service', 'Kit'], po: null },
  results: {
    total: { value: { amount: 540, currency: 'EUR' }, text: '540.00 EUR', start: 1, end: 2, probability: 0.99 },
    products: { values: [{ value: 'Service', text: 'Service', probability: 0.92 }, { value: 'Kit', text: 'Kit', probability: 0.91 }] },
    po: { value: null, text: null, probability: 1 },
  },
  meta: { model: 'levanto-sage-2' },
};
const FIELDS = { total: { type: 'money' as const }, products: ['a product billed'] as [string], po: 'purchase order number' };

describe('LevantoExtractTool', () => {
  it('with fixed fields takes only content and calls /v1/extract', async () => {
    const { fetch, calls } = mockFetch({ body: EXTRACTED });
    const tool = new LevantoExtractTool({ apiKey: KEY, fields: FIELDS, fetch });
    expect(tool.name).toBe('levanto_extract');
    expect(Object.keys((tool.schema as any).properties)).toEqual(['content']);
    expect(tool.description).toContain('total, products, po');
    const data = await tool.extract('INVOICE ...');
    expect(calls[0].url).toBe('https://api.levanto.ai/v1/extract');
    expect(calls[0].headers.get('authorization')).toBe(`Bearer ${KEY}`);
    expect(calls[0].body).toEqual({ content: 'INVOICE ...', extract: FIELDS });
    expect(data.values.total).toEqual({ amount: 540, currency: 'EUR' });
  });

  it('answers an agent tool call with values, sources and the full response as artifact', async () => {
    const { fetch } = mockFetch({ body: EXTRACTED });
    const tool = new LevantoExtractTool({ apiKey: KEY, fetch });
    expect((tool.schema as any).required).toEqual(['content', 'fields']);
    const message = await tool.invoke({ name: 'levanto_extract', args: { content: 'INVOICE ...', fields: FIELDS }, id: 't1', type: 'tool_call' });
    expect(message.tool_call_id).toBe('t1');
    expect(JSON.parse(message.content as string)).toEqual({
      values: EXTRACTED.values,
      sources: {
        total: { text: '540.00 EUR', probability: 0.99 },
        products: [{ text: 'Service', probability: 0.92 }, { text: 'Kit', probability: 0.91 }],
        po: null,
      },
    });
    expect(message.artifact).toEqual(EXTRACTED);
  });

  it('retries 503, stops on 413, validates input and keeps the key out of JSON', async () => {
    let m = mockFetch({ status: 503, body: { detail: 'busy' } }, { body: EXTRACTED });
    await new LevantoExtractTool({ apiKey: KEY, fields: FIELDS, fetch: m.fetch }).extract('x');
    expect(m.calls).toHaveLength(2);
    m = mockFetch({ status: 413, body: { detail: 'Content plus definitions exceed 16384 tokens' } });
    const tool = new LevantoExtractTool({ apiKey: KEY, fields: FIELDS, fetch: m.fetch });
    const error = await tool.extract('x').catch(e => e);
    expect(error).toBeInstanceOf(LevantoAPIError);
    expect(error.message).toMatch(/413: Content plus definitions/);
    expect(m.calls).toHaveLength(1);
    const open = new LevantoExtractTool({ apiKey: KEY, fetch: m.fetch });
    await expect(open.extract('x')).rejects.toThrow(/Say which fields/);
    await expect(open.extract('  ', FIELDS)).rejects.toThrow(/document's text/);
    expect(() => new LevantoExtractTool({ apiKey: KEY, fields: {} })).toThrow(/at least one field/);
    expect(JSON.stringify(tool)).not.toContain(KEY);
    expect(() => new LevantoExtractTool()).toThrow(/LEVANTO_API_KEY/);
  });

  it('extractBatch sends every document in one /v1/extract/batch request', async () => {
    const BATCH = { results: [{ ok: true, values: EXTRACTED.values, results: EXTRACTED.results }, { ok: false, error: 'too long' }], meta: { model: 'levanto-sage-2' } };
    const m = mockFetch({ status: 503, body: { detail: 'busy' } }, { body: BATCH });
    const tool = new LevantoExtractTool({ apiKey: KEY, fields: FIELDS, fetch: m.fetch });
    const data = await tool.extractBatch(['INVOICE 1', 'INVOICE 2']);
    expect(m.calls).toHaveLength(2);
    expect(m.calls[1].url).toBe('https://api.levanto.ai/v1/extract/batch');
    expect(m.calls[1].body).toEqual({ contents: ['INVOICE 1', 'INVOICE 2'], extract: FIELDS });
    expect(data.results[0].values?.total).toEqual({ amount: 540, currency: 'EUR' });
    expect(data.results[1].ok).toBe(false);
    await expect(tool.extractBatch([])).rejects.toThrow(/1 to 64/);
    await expect(tool.extractBatch(Array(65).fill('x'))).rejects.toThrow(/1 to 64/);
    await expect(tool.extractBatch(['ok', ' '])).rejects.toThrow(/document's text/);
    await expect(new LevantoExtractTool({ apiKey: KEY, fetch: m.fetch }).extractBatch(['x'])).rejects.toThrow(/Say which fields/);
    expect(m.calls).toHaveLength(2);
  });
});
