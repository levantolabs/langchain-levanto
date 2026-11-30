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

const PNG_URI = 'data:image/png;base64,iVBORw0KGgo=';
const BATCH = {
  results: [
    {
      answers: [
        { ok: true, result: { id: 'refund', kind: 'yesno', result: { answer: 'yes', probability: 0.82 } } },
        { ok: false, result: null, error: 'failed' },
      ],
    },
    { answers: [{ ok: true, result: { id: 'q1', kind: 'sort', result: { sorted: ['1', '0'] } } }] },
  ],
  meta: { request_count: 2, question_count: 3 },
};
const YESNO = { kind: 'yesno', instructions: '?' } as const;

describe('LevantoDecideTool.decideBatch', () => {
  it('sends every kind in one /decide/batch request', async () => {
    const { fetch, calls } = mockFetch(BATCH);
    const data = await new LevantoDecideTool({ apiKey: KEY, fetch }).decideBatch(
      [
        {
          content: 'Charged twice, app crashes.',
          questions: [
            { kind: 'yesno', id: 'refund', instructions: 'Refund?' },
            { kind: 'choice', instructions: 'Team?', options: ['billing', 'tech'] },
            { kind: 'scale', instructions: 'Urgency?', levels: ['low', 'high'] },
            { kind: 'tags', tags: ['billing', 'bug'], grounding: { trigger: 'never' } },
          ],
        },
        { items: ['Typo', 'Site down'], questions: [{ kind: 'sort', instructions: 'Most urgent first' }] },
        { image: PNG_URI, content: 'Screenshot from a ticket.', questions: [{ kind: 'yesno', instructions: 'An error?' }] },
      ],
      { reasoning: 'auto' },
    );
    expect(calls[0].url).toBe('https://api.levanto.ai/decide/batch');
    expect(calls[0].body).toEqual({
      requests: [
        {
          content: 'Charged twice, app crashes.',
          questions: [
            { kind: 'yesno', id: 'refund', instructions: 'Refund?' },
            { kind: 'choice', id: 'q2', instructions: 'Team?', options: [{ option: 'billing' }, { option: 'tech' }] },
            { kind: 'scale', id: 'q3', instructions: 'Urgency?', levels: [{ level: 0, description: 'low' }, { level: 1, description: 'high' }] },
            { kind: 'tags', id: 'q4', tags: [{ id: 'billing' }, { id: 'bug' }], grounding: { trigger: 'never' } },
          ],
        },
        {
          content: { kind: 'list', value: [{ id: '0', content: 'Typo' }, { id: '1', content: 'Site down' }] },
          questions: [{ kind: 'sort', id: 'q1', instructions: 'Most urgent first' }],
        },
        {
          content: { kind: 'image', media: PNG_URI, text: 'Screenshot from a ticket.' },
          questions: [{ kind: 'yesno', id: 'q1', instructions: 'An error?' }],
        },
      ],
      reasoning: 'auto',
    });
    expect(data.results[0].answers[0].result?.result.probability).toBe(0.82);
    expect(data.results[0].answers[1].ok).toBe(false);
  });

  it('retries a 503 and leaves reasoning out unless set', async () => {
    const bodies: any[] = [];
    let n = 0;
    const fetch = (async (_input: RequestInfo | URL, init?: RequestInit) => {
      bodies.push(JSON.parse(String(init?.body)));
      n += 1;
      return n === 1
        ? new Response(JSON.stringify({ detail: 'busy' }), { status: 503 })
        : new Response(JSON.stringify(BATCH), { headers: { 'content-type': 'application/json' } });
    }) as typeof globalThis.fetch;
    const data = await new LevantoDecideTool({ apiKey: KEY, fetch }).decideBatch([{ content: 'x', questions: [YESNO] }]);
    expect(bodies).toHaveLength(2);
    expect(bodies[1]).not.toHaveProperty('reasoning');
    expect(data.meta.request_count).toBe(2);
  });

  const cases: [any, RegExp][] = [
    [[], /list of groups/],
    [[{ content: 'x', questions: [] }], /at least 1 question/],
    [[{ content: 'x', questions: [YESNO], extra: 1 }], /unknown field extra/],
    [[{ content: 'x', questions: [{ ...YESNO, extra: 1 }] }], /unknown field extra/],
    [[{ content: 'x', questions: [{ kind: 'nope', instructions: '?' }] }], /kind must be one of/],
    [[{ questions: [YESNO] }], /requests\[0\]: give the text/],
    [[{ content: 'x', questions: [{ kind: 'yesno' }] }], /needs `instructions`/],
    [[{ content: 'x', questions: [{ kind: 'choice', instructions: '?' }] }], /needs `options`/],
    [[{ content: 'x', questions: [{ ...YESNO, id: 'a' }, { ...YESNO, id: 'a' }] }], /used twice/],
    [[{ items: ['a', 'b'], questions: [{ kind: 'sort', instructions: '?' }, YESNO] }], /only sort/],
    [[{ content: 'x', items: ['a', 'b'], questions: [{ kind: 'sort', instructions: '?' }] }], /not in content/],
    [[{ content: 'x', items: ['a', 'b'], questions: [YESNO] }], /`items` are for sort/],
    [[{ items: ['a', 'b'], questions: [{ kind: 'sort', instructions: '?', grounding: {} }] }], /`grounding` doesn't/],
    [[{ image: 'https://x/y.png', questions: [YESNO] }], /data:/],
    [[{ image: PNG_URI, questions: [{ ...YESNO, grounding: {} }] }], /`grounding` doesn't/],
    [[{ image: PNG_URI, questions: [{ kind: 'choice', instructions: '?', options: [...'abcdefghijklmnopqrstu'] }] }], /up to 20/],
  ];
  for (const [requests, match] of cases) {
    it(`refuses ${JSON.stringify(requests).slice(0, 80)}`, async () => {
      const { fetch, calls } = mockFetch(BATCH);
      await expect(new LevantoDecideTool({ apiKey: KEY, fetch }).decideBatch(requests)).rejects.toThrow(match);
      expect(calls).toHaveLength(0);
    });
  }

  it('refuses an unknown reasoning', async () => {
    const { fetch, calls } = mockFetch(BATCH);
    await expect(new LevantoDecideTool({ apiKey: KEY, fetch }).decideBatch([{ content: 'x', questions: [YESNO] }], { reasoning: 'max' as any })).rejects.toThrow(/off, auto or on/);
    expect(calls).toHaveLength(0);
  });
});
