import { Document } from '@langchain/core/documents';
import { describe, expect, it } from 'vitest';
import { LevantoDecideTool, LevantoReranker } from '../../src/index.js';

const KEY = 'lv_live_test';

function mockFetch(body: unknown) {
  const calls: { url: string; body: any }[] = [];
  const fetchFn = (async (input: RequestInfo | URL, init?: RequestInit) => {
    const request = new Request(input, init);
    calls.push({ url: request.url, body: JSON.parse((await request.text()) || 'null') });
    return new Response(JSON.stringify(body), { headers: { 'content-type': 'application/json' } });
  }) as typeof globalThis.fetch;
  return { fetch: fetchFn, calls };
}

const DOCS = [
  new Document({ pageContent: 'Bananas are yellow.', metadata: { src: 'a' } }),
  new Document({ pageContent: 'Paris is the capital of France.', metadata: { src: 'b' } }),
  new Document({ pageContent: 'The Eiffel Tower is in Paris.', metadata: { src: 'c' } }),
];

describe('LevantoReranker', () => {
  it('sorts with /decide and keeps topN', async () => {
    const { fetch, calls } = mockFetch({ result: { sorted: ['1', '2', '0'], confidence: 0.76 } });
    const out = await new LevantoReranker({ apiKey: KEY, fetch, topN: 2 }).compressDocuments(DOCS, 'capital of France?');
    expect(calls[0].url).toBe('https://api.levanto.ai/decide');
    expect(calls[0].body).toEqual({
      content: { kind: 'list', value: DOCS.map((d, i) => ({ id: String(i), content: d.pageContent })) },
      question: { kind: 'sort', id: 'rerank', instructions: 'Most relevant to this query first: capital of France?' },
    });
    expect(out.map(d => d.metadata)).toEqual([
      { src: 'b', rank: 1 },
      { src: 'c', rank: 2 },
    ]);
    expect(DOCS[1].metadata).toEqual({ src: 'b' });
    expect(JSON.stringify(new LevantoReranker({ apiKey: KEY }))).not.toContain(KEY);
  });

  it('keeps all with topN null, appends ids Sage left out, and checks limits', async () => {
    const { fetch, calls } = mockFetch({ result: { sorted: ['2'] } });
    const all = await new LevantoReranker({ apiKey: KEY, fetch, topN: null }).compressDocuments(DOCS, 'q');
    expect(all.map(d => d.metadata.src)).toEqual(['c', 'a', 'b']);
    const reranker = new LevantoReranker({ apiKey: KEY, fetch });
    expect((await reranker.compressDocuments(DOCS.slice(0, 1), 'q'))[0].metadata.rank).toBe(1);
    await expect(reranker.compressDocuments(Array(121).fill(DOCS[0]), 'q')).rejects.toThrow(/up to 120/);
    expect(calls).toHaveLength(1);
  });
});

describe('LevantoDecideTool', () => {
  const cases = [
    {
      args: { kind: 'yesno', instructions: 'Refund?', content: 'Refund me' },
      question: { kind: 'yesno', id: 'yesno', instructions: 'Refund?' },
      reply: { answer: 'yes', probability: 0.99 },
      answer: { answer: 'yes', probability: 0.99 },
    },
    {
      args: { kind: 'choice', instructions: 'Team?', content: 'x', options: ['billing', 'tech'] },
      question: { kind: 'choice', id: 'choice', instructions: 'Team?', options: [{ option: 'billing' }, { option: 'tech' }] },
      reply: { chosen: 'billing', probability: 0.9, probabilities: [] },
      answer: { choice: 'billing', probability: 0.9 },
    },
    {
      args: { kind: 'scale', instructions: 'Urgency?', content: 'x', levels: ['low', 'mid', 'high'] },
      question: {
        kind: 'scale',
        id: 'scale',
        instructions: 'Urgency?',
        levels: [
          { level: 0, description: 'low' },
          { level: 1, description: 'mid' },
          { level: 2, description: 'high' },
        ],
      },
      reply: { expectation: 1.8, confidence: 0.8 },
      answer: { level: 'high', score: 1.8, confidence: 0.8 },
    },
    {
      args: { kind: 'tags', instructions: 'Topics?', content: 'x', tags: ['billing', 'bug'] },
      question: { kind: 'tags', id: 'tags', instructions: 'Topics?', tags: [{ id: 'billing' }, { id: 'bug' }] },
      reply: { tags: [{ id: 'billing', probability: 0.99999, applies: true }, { id: 'bug', probability: 0.1, applies: false }] },
      answer: { tags: { billing: 1, bug: 0.1 } },
    },
  ] as const;

  for (const c of cases) {
    it(`asks a ${c.args.kind} question`, async () => {
      const { fetch, calls } = mockFetch({ result: c.reply });
      const content = await new LevantoDecideTool({ apiKey: KEY, fetch }).invoke(c.args as any);
      expect(calls[0].url).toBe('https://api.levanto.ai/decide');
      expect(calls[0].body).toEqual({ content: c.args.content, question: c.question });
      expect(JSON.parse(String(content))).toEqual(c.answer);
    });
  }

  it('sorts items in an agent tool call, with the response as artifact', async () => {
    const { fetch, calls } = mockFetch({ result: { sorted: ['1', '0'], confidence: 0.7 } });
    const message: any = await new LevantoDecideTool({ apiKey: KEY, fetch }).invoke({
      name: 'levanto_decide',
      args: { kind: 'sort', instructions: 'Most urgent first', items: ['Typo on page', 'Site down'] },
      id: 't1',
      type: 'tool_call',
    });
    expect(calls[0].body.content.value[1]).toEqual({ id: '1', content: 'Site down' });
    expect(JSON.parse(message.content)).toEqual({ sorted: ['Site down', 'Typo on page'], confidence: 0.7 });
    expect(message.artifact.result.sorted).toEqual(['1', '0']);
  });

  it('says what is missing', async () => {
    const { fetch, calls } = mockFetch({});
    const tool = new LevantoDecideTool({ apiKey: KEY, fetch });
    await expect(tool.invoke({ kind: 'choice', instructions: 'Team?', content: 'x' })).rejects.toThrow(/needs `options`/);
    await expect(tool.invoke({ kind: 'yesno', instructions: 'Refund?' })).rejects.toThrow(/needs `content`/);
    expect(calls).toHaveLength(0);
    expect(JSON.stringify(tool)).not.toContain(KEY);
  });
});
