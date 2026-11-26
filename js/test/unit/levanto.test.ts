import type { Question } from '@langchain/core/decisions';
import { AIMessage, HumanMessage } from '@langchain/core/messages';
import { afterEach, describe, expect, it } from 'vitest';
import { z } from 'zod';
import { ChatLevanto, LevantoAPIError, LevantoDecisionModel } from '../../src/index.js';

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

  it('rejects box questions, images and missing answers', async () => {
    const { fetch, calls } = mockFetch({ body: ANSWERS });
    const sage = new LevantoDecisionModel({ apiKey: KEY, fetch });
    await expect(sage.invoke({ state: 'x', questions: { where: { type: 'box', instructions: 'Logo' } } })).rejects.toThrow(/box/);
    const image = new HumanMessage({ content: [{ type: 'image', source_type: 'base64', data: 'AAAA', mime_type: 'image/png' }] });
    await expect(sage.invoke({ state: [image], questions: { refund: QUESTIONS.refund } })).rejects.toThrow(/POST \/decide/);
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
