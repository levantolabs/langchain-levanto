import type { CallbackManagerForToolRun } from '@langchain/core/callbacks/manager';
import { StructuredTool, type ToolParams, type ToolRunnableConfig } from '@langchain/core/tools';
import { AsyncCaller, type AsyncCallerParams } from '@langchain/core/utils/async_caller';
import { getEnvironmentVariable } from '@langchain/core/utils/env';
import { stopUnlessRetryable, toError } from './decision_models.js';
import { DEFAULT_BASE_URL, USER_AGENT } from './version.js';

/** A field: a description, `{ type, definition }`, or a one-item list for every mention. */
export type ExtractField =
  | string
  | { type?: 'text' | 'integer' | 'decimal' | 'money' | 'date' | 'time' | 'duration'; definition?: string }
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

const FIELDS_HELP =
  'Field name → what to extract. A field is a description string, {"type", "definition"} with type text, integer, ' +
  'decimal, money, date, time or duration, or a one-item list for every mention, e.g. ["a product billed"].';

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
    const extract = this.fields ?? fields;
    if (!extract || Object.keys(extract).length === 0) throw new Error('Say which fields to extract: pass fields, or set them on the tool.');
    const body = JSON.stringify({ content, extract });
    return this.caller.callWithOptions({ signal: options.signal }, async () => {
      const timeout = AbortSignal.timeout(this.timeout);
      const response = await this.fetchImpl(`${this.baseUrl}/v1/extract`, {
        method: 'POST',
        headers: { Authorization: `Bearer ${this.apiKey}`, 'Content-Type': 'application/json', 'User-Agent': USER_AGENT },
        body,
        signal: options.signal ? AbortSignal.any([options.signal, timeout]) : timeout,
      });
      const text = await response.text();
      if (!response.ok) throw toError(response.status, text);
      return JSON.parse(text) as ExtractResponse;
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
