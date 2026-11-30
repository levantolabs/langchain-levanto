import type { CallbackManagerForToolRun } from '@langchain/core/callbacks/manager';
import { StructuredTool, type ToolParams, type ToolRunnableConfig } from '@langchain/core/tools';
import { AsyncCaller, type AsyncCallerParams } from '@langchain/core/utils/async_caller';
import { getEnvironmentVariable } from '@langchain/core/utils/env';
import { stopUnlessRetryable, toError } from './decision_models.js';
import { postJson, type Http } from './http.js';
import { DEFAULT_BASE_URL, USER_AGENT } from './version.js';

/** A field: a description, `{ type, definition }`, or a one-item list for every mention. */
export type ExtractField =
  | string
  | { type?: 'text' | 'integer' | 'decimal' | 'money' | 'date' | 'time' | 'datetime' | 'duration'; definition?: string }
  | [string | { type?: string; definition?: string }];

export interface LevantoExtractToolFields extends ToolParams, AsyncCallerParams {
  /** What to extract, fixed for every call. Leave out to let the agent choose the fields. */
  fields?: Record<string, ExtractField>;
  name?: string;
  description?: string;
  /** Levanto API key. Defaults to the `LEVANTO_API_KEY` environment variable. */
  apiKey?: string;
  /** Defaults to the `LEVANTO_BASE_URL` environment variable, then `https://api.levanto.ai`. */
  baseUrl?: string;
  /** Milliseconds per request. Defaults to 30 000. */
  timeout?: number;
  /** Custom fetch, for proxies or tests. */
  fetch?: typeof fetch;
}

/** The `/v1/extract` response. */
export interface ExtractResponse {
  values: Record<string, unknown>;
  results: Record<string, unknown>;
  meta?: Record<string, unknown>;
}

/** The `/v1/extract/batch` response: one item per document, in request order. */
export interface ExtractBatchResponse {
  results: Array<{ ok: boolean; values?: Record<string, unknown>; results?: Record<string, unknown>; error?: string | null }>;
  meta?: Record<string, unknown>;
}

const FIELDS_HELP =
  'Field name → what to extract. A field is a description string, {"type", "definition"} with type text, integer, ' +
  'decimal, money, date, time, datetime or duration, or a one-item list for every mention, e.g. ["a product billed"].';

const CONTENT = { type: 'string', description: "The document text." } as const;

type Input = { content: string; fields?: Record<string, ExtractField> };

/**
 * Levanto Sage extraction: typed values out of a document.
 *
 * Give it `fields` to fix what it extracts (the agent then passes only the document), or leave
 * them out and let the agent choose the fields on each call. Values the document doesn't state,
 * or that Sage isn't sure of, come back as `null`.
 *
 * @example
 * ```ts
 * const invoices = new LevantoExtractTool({
 *   fields: { vendor: 'the company issuing the invoice', total: { type: 'money' }, due_date: { type: 'date' } },
 * });
 * (await invoices.extract(invoiceText)).values; // { vendor: 'Nordlicht GmbH', total: { amount: 540, currency: 'EUR' }, ... }
 * (await invoices.extractBatch([firstText, secondText])).results[1].values;
 * const agent = createAgent({ model, tools: [invoices] });
 * ```
 */
export class LevantoExtractTool extends StructuredTool {
  static lc_name() {
    return 'LevantoExtractTool';
  }

  name = 'levanto_extract';
  description: string;
  schema: Record<string, unknown>;
  responseFormat = 'content_and_artifact' as const;

  readonly fields?: Record<string, ExtractField>;
  readonly baseUrl: string;
  readonly timeout: number;
  protected declare apiKey: string;
  protected caller: AsyncCaller;
  protected fetchImpl: typeof fetch;

  constructor(options: LevantoExtractToolFields = {}) {
    const { apiKey: given, fetch: fetchImpl, fields, ...rest } = options;
    super(rest);
    const apiKey = (given ?? getEnvironmentVariable('LEVANTO_API_KEY') ?? '').trim();
    if (!apiKey) throw new Error('Levanto API key is required. Pass `apiKey` or set `LEVANTO_API_KEY`.');
    if (fields && Object.keys(fields).length === 0) throw new Error('fields must name at least one field.');
    Object.defineProperty(this, 'apiKey', { value: apiKey, enumerable: false });
    this.fields = fields;
    if (options.name) this.name = options.name;
    this.description =
      options.description ??
      (fields
        ? `Extract ${Object.keys(fields).join(', ')} from a document's text. A value is null when the document doesn't state it.`
        : "Extract typed values from a document's text. A value is null when the document doesn't state it. " +
          'Values come only from what the text states: extract the parts and compute in code.');
    this.schema = fields
      ? { type: 'object', properties: { content: CONTENT }, required: ['content'] }
      : {
          type: 'object',
          properties: { content: CONTENT, fields: { type: 'object', description: FIELDS_HELP, additionalProperties: true } },
          required: ['content', 'fields'],
        };
    this.baseUrl = (options.baseUrl ?? (getEnvironmentVariable('LEVANTO_BASE_URL') || DEFAULT_BASE_URL)).replace(/\/+$/, '');
    this.timeout = options.timeout ?? 30_000;
    this.fetchImpl = fetchImpl ?? ((input, init) => globalThis.fetch(input, init));
    this.caller = new AsyncCaller({ maxRetries: 2, onFailedAttempt: stopUnlessRetryable, ...rest });
  }

  /** Calls `POST /v1/extract` and returns its response: `values`, `results` and `meta`. */
  async extract(content: string, fields?: Record<string, ExtractField>, options: { signal?: AbortSignal } = {}): Promise<ExtractResponse> {
    if (typeof content !== 'string' || !content.trim()) throw new Error("content must be the document's text.");
    return this.post<ExtractResponse>('/v1/extract', { content, extract: this.fieldsFor(fields) }, options.signal);
  }

  /**
   * Calls `POST /v1/extract/batch`: the same fields from up to 64 documents in one request.
   * Returns `results`, one item per document in order (`ok`, then `values` and `results`, or `error`), and `meta`.
   */
  async extractBatch(contents: string[], fields?: Record<string, ExtractField>, options: { signal?: AbortSignal } = {}): Promise<ExtractBatchResponse> {
    if (!Array.isArray(contents) || contents.length < 1 || contents.length > 64) throw new Error('contents must be a list of 1 to 64 documents.');
    if (contents.some((c) => typeof c !== 'string' || !c.trim())) throw new Error("Each of contents must be a document's text.");
    return this.post<ExtractBatchResponse>('/v1/extract/batch', { contents, extract: this.fieldsFor(fields) }, options.signal);
  }

  private fieldsFor(fields?: Record<string, ExtractField>): Record<string, ExtractField> {
    const extract = this.fields ?? fields;
    if (!extract || Object.keys(extract).length === 0) throw new Error('Say which fields to extract: pass fields, or set them on the tool.');
    return extract;
  }

  private async post<T>(path: string, payload: unknown, signal?: AbortSignal): Promise<T> {
    const body = JSON.stringify(payload);
    return this.caller.callWithOptions({ signal }, async () => {
      const timeout = AbortSignal.timeout(this.timeout);
      const response = await this.fetchImpl(`${this.baseUrl}${path}`, {
        method: 'POST',
        headers: { Authorization: `Bearer ${this.apiKey}`, 'Content-Type': 'application/json', 'User-Agent': USER_AGENT },
        body,
        signal: signal ? AbortSignal.any([signal, timeout]) : timeout,
      });
      const text = await response.text();
      if (!response.ok) throw toError(response.status, text);
      return JSON.parse(text) as T;
    });
  }

  protected async _call(input: Input, _runManager?: CallbackManagerForToolRun, config?: ToolRunnableConfig): Promise<[string, ExtractResponse]> {
    const data = await this.extract(input.content, input.fields, { signal: config?.signal });
    return [JSON.stringify(summarize(data)), data];
  }
}

/** The values, plus each field's source text and probability (lists: one per mention). */
export function summarize(data: ExtractResponse): { values: Record<string, unknown>; sources: Record<string, unknown> } {
  const evidence = (r: any) => (r && typeof r === 'object' && r.value != null ? { text: r.text, probability: r.probability } : null);
  const sources: Record<string, unknown> = {};
  for (const [name, r] of Object.entries(data.results ?? {})) {
    sources[name] = Array.isArray((r as any)?.values) ? (r as any).values.map(evidence) : evidence(r);
  }
  return { values: data.values ?? {}, sources };
}

const list = (description: string) => ({ type: 'array', items: { type: 'string' }, description }) as const;

const DECIDE_SCHEMA = {
  type: 'object',
  properties: {
    kind: {
      type: 'string',
      enum: ['yesno', 'choice', 'scale', 'tags', 'sort'],
      description: 'yesno: a probability. choice: one of `options`. scale: a level from `levels`. tags: which of `tags` apply. sort: `items` in the order asked.',
    },
    instructions: { type: 'string', description: "The question, or for sort the order wanted (e.g. 'most urgent first')." },
    content: { type: 'string', description: 'The text to judge. Not used by sort.' },
    options: list('choice: 2 to 256 options.'),
    levels: list('scale: 2 to 26 levels, lowest first.'),
    tags: list('tags: 1 to 120 tags.'),
    items: list('sort: 2 to 120 items.'),
  },
  required: ['kind', 'instructions'],
} as const;

export interface DecideInput {
  kind: 'yesno' | 'choice' | 'scale' | 'tags' | 'sort';
  instructions: string;
  content?: string;
  options?: string[];
  levels?: string[];
  tags?: string[];
  items?: string[];
}

export interface LevantoDecideToolFields extends ToolParams, AsyncCallerParams {
  name?: string;
  description?: string;
  /** Levanto API key. Defaults to the `LEVANTO_API_KEY` environment variable. */
  apiKey?: string;
  /** Defaults to the `LEVANTO_BASE_URL` environment variable, then `https://api.levanto.ai`. */
  baseUrl?: string;
  /** Milliseconds per request. Defaults to 30 000. */
  timeout?: number;
  /** Custom fetch, for proxies or tests. */
  fetch?: typeof fetch;
}

/**
 * Levanto Sage as an agent tool: yes/no, choice, scale, tags and sort.
 *
 * Returns the answer as JSON; the full API response is the tool message's `artifact`.
 *
 * @example
 * ```ts
 * const decide = new LevantoDecideTool();
 * await decide.invoke({ kind: 'tags', instructions: 'Which topics does it raise?', content: 'I was charged twice and the app crashes.', tags: ['billing', 'bug', 'shipping'] });
 * // '{"tags":{"billing":1,"bug":1,"shipping":0}}'
 * const agent = createAgent({ model, tools: [decide] });
 * ```
 */
export class LevantoDecideTool extends StructuredTool {
  static lc_name() {
    return 'LevantoDecideTool';
  }

  name = 'levanto_decide';
  description =
    'Answer a question about a text with a typed result: yes/no with a probability, one of a few options, ' +
    'a level on a scale, which tags apply, or a list sorted as asked.';
  schema: Record<string, unknown> = DECIDE_SCHEMA;
  responseFormat = 'content_and_artifact' as const;
  protected declare http: Http;

  constructor(options: LevantoDecideToolFields = {}) {
    const { apiKey: given, fetch: fetchImpl, ...rest } = options;
    super(rest);
    const apiKey = (given ?? getEnvironmentVariable('LEVANTO_API_KEY') ?? '').trim();
    if (!apiKey) throw new Error('Levanto API key is required. Pass `apiKey` or set `LEVANTO_API_KEY`.');
    if (options.name) this.name = options.name;
    if (options.description) this.description = options.description;
    const http: Http = {
      baseUrl: (options.baseUrl ?? (getEnvironmentVariable('LEVANTO_BASE_URL') || DEFAULT_BASE_URL)).replace(/\/+$/, ''),
      apiKey,
      timeout: options.timeout ?? 30_000,
      caller: new AsyncCaller({ maxRetries: 2, onFailedAttempt: stopUnlessRetryable, ...rest }),
      fetchImpl: fetchImpl ?? ((input, init) => globalThis.fetch(input, init)),
    };
    Object.defineProperty(this, 'http', { value: http, enumerable: false });
  }

  protected async _call(input: DecideInput, _runManager?: CallbackManagerForToolRun, config?: ToolRunnableConfig): Promise<[string, any]> {
    const data = await postJson(this.http, '/decide', decidePayload(input), config?.signal);
    return [JSON.stringify(decideAnswer(input, data)), data];
  }
}

function need(values: string[] | undefined, name: string, kind: string): string[] {
  if (!values || values.length === 0) throw new Error(`A ${kind} question needs \`${name}\`.`);
  return values;
}

/** The `POST /decide` body for one tool call. */
export function decidePayload(r: DecideInput): Record<string, unknown> {
  const question: Record<string, unknown> = { kind: r.kind, id: r.kind, instructions: r.instructions };
  let content: unknown;
  if (r.kind === 'sort') {
    content = { kind: 'list', value: need(r.items, 'items', r.kind).map((item, i) => ({ id: String(i), content: item })) };
  } else {
    if (!r.content) throw new Error(`A ${r.kind} question needs \`content\`.`);
    content = r.content;
  }
  if (r.kind === 'choice') question.options = need(r.options, 'options', r.kind).map(option => ({ option }));
  if (r.kind === 'scale') question.levels = need(r.levels, 'levels', r.kind).map((description, level) => ({ level, description }));
  if (r.kind === 'tags') question.tags = need(r.tags, 'tags', r.kind).map(id => ({ id }));
  return { content, question };
}

/** The answer in the words of the request. */
export function decideAnswer(r: DecideInput, data: any): Record<string, unknown> {
  const result = data?.result ?? {};
  switch (r.kind) {
    case 'yesno':
      return { answer: result.answer, probability: result.probability };
    case 'choice':
      return { choice: result.chosen, probability: result.probability };
    case 'scale': {
      const e = result.expectation;
      return { level: typeof e === 'number' ? (r.levels?.[Math.round(e)] ?? null) : null, score: e, confidence: result.confidence };
    }
    case 'tags':
      return { tags: Object.fromEntries((result.tags ?? []).map((t: any) => [t.id, Math.round((t.probability ?? 0) * 1e4) / 1e4])) };
    default: {
      const items = r.items ?? [];
      const sorted = (result.sorted ?? []).map(Number).filter((i: number) => Number.isInteger(i) && i >= 0 && i < items.length);
      return { sorted: sorted.map((i: number) => items[i]), confidence: result.confidence };
    }
  }
}
