import {
  BaseDecisionModel,
  parseClassifierResponse,
  type ClassifierResponse,
  type Question,
  type State,
} from '@langchain/core/decisions';
import { BaseMessage } from '@langchain/core/messages';
import type { RunnableConfig } from '@langchain/core/runnables';
import { AsyncCaller, type AsyncCallerParams } from '@langchain/core/utils/async_caller';
import { getEnvironmentVariable } from '@langchain/core/utils/env';
import * as decisions from './decisions.js';
import { DEFAULT_BASE_URL, USER_AGENT } from './version.js';

export interface LevantoDecisionModelFields extends AsyncCallerParams {
  /** `sage-latest` (default) or a pinned Sage model such as `levanto-sage-2`. */
  model?: string;
  /** Levanto API key. Defaults to the `LEVANTO_API_KEY` environment variable. */
  apiKey?: string;
  /** Defaults to the `LEVANTO_BASE_URL` environment variable, then `https://api.levanto.ai`. */
  baseUrl?: string;
  /** `off` (the API's default), `auto` or `on`. Reasoning answers take several seconds. */
  reasoning?: 'off' | 'auto' | 'on';
  /** Search the web before answering: one config, or `{ questionId: config }`. */
  grounding?: Record<string, unknown>;
  /** Milliseconds per request. Defaults to 15 000, or 60 000 with reasoning `auto` or `on`. */
  timeout?: number;
  /** Custom fetch, for proxies or tests. */
  fetch?: typeof fetch;
}

export class LevantoAPIError extends Error {
  constructor(
    readonly status: number,
    message: string,
    readonly code?: string,
  ) {
    super(`Levanto API error ${status}${code ? ` (${code})` : ''}: ${message}`);
    this.name = 'LevantoAPIError';
  }
}

const RETRY_STATUS = new Set([429, 502, 503]);

/**
 * Levanto Sage: typed answers about text, JSON, chat messages and images.
 *
 * Answers `noul` (yes/no), `choice` and `score` questions with full probabilities. Use it
 * directly, or as the `classifier` of LangChain's auto-mode and model-router middleware.
 *
 * @example
 * ```ts
 * const sage = new LevantoDecisionModel();
 * const response = await sage.invoke({
 *   state: 'I was charged twice. Please refund the duplicate today.',
 *   questions: { refund: { type: 'noul', instructions: 'Is the customer asking for money back?' } },
 * });
 * response.nouls.refund.noul; // 0.997
 * ```
 */
export class LevantoDecisionModel extends BaseDecisionModel {
  static lc_name() {
    return 'LevantoDecisionModel';
  }

  lc_serializable = true;
  lc_namespace = ['langchain_levanto', 'decision_models'];

  get lc_secrets(): Record<string, string> {
    return { apiKey: 'LEVANTO_API_KEY' };
  }

  readonly baseUrl: string;
  readonly timeout: number;
  readonly reasoning?: 'off' | 'auto' | 'on';
  readonly grounding?: Record<string, unknown>;
  protected declare apiKey: string;
  protected caller: AsyncCaller;
  protected fetchImpl: typeof fetch;

  constructor(fields: LevantoDecisionModelFields = {}) {
    const { apiKey: given, fetch: fetchImpl, ...serializable } = fields;
    super({ ...serializable, model: (fields.model ?? 'sage-latest').trim() });
    const apiKey = (given ?? getEnvironmentVariable('LEVANTO_API_KEY') ?? '').trim();
    if (!apiKey) throw new Error('Levanto API key is required. Pass `apiKey` or set `LEVANTO_API_KEY`.');
    Object.defineProperty(this, 'apiKey', { value: apiKey, enumerable: false });
    this.baseUrl = (fields.baseUrl ?? (getEnvironmentVariable('LEVANTO_BASE_URL') || DEFAULT_BASE_URL)).replace(/\/+$/, '');
    this.reasoning = fields.reasoning;
    this.grounding = fields.grounding;
    this.timeout = fields.timeout ?? (fields.reasoning === 'auto' || fields.reasoning === 'on' ? 60_000 : 15_000);
    this.fetchImpl = fetchImpl ?? ((input, init) => globalThis.fetch(input, init));
    this.caller = new AsyncCaller({ maxRetries: 2, onFailedAttempt: stopUnlessRetryable, ...fields });
  }

  get _provider() {
    return 'levanto';
  }

  async _classify(state: State, questions: Record<string, Question>, config?: Partial<RunnableConfig>): Promise<ClassifierResponse> {
    const [endpoint, payload] = this.request(state, questions);
    const body = JSON.stringify(payload);
    return this.caller.callWithOptions({ signal: config?.signal }, async () => {
      const signal = config?.signal ? AbortSignal.any([config.signal, AbortSignal.timeout(this.timeout)]) : AbortSignal.timeout(this.timeout);
      const response = await this.fetchImpl(`${this.baseUrl}${endpoint}`, {
        method: 'POST',
        headers: { Authorization: `Bearer ${this.apiKey}`, 'Content-Type': 'application/json', 'User-Agent': USER_AGENT },
        body,
        signal,
      });
      const text = await response.text();
      if (!response.ok) throw toError(response.status, text);
      let data = JSON.parse(text);
      if (endpoint === '/v1/decisions') {
        const usage = data.usage ?? {};
        data = {
          ...data,
          answers: decisions.parseAnswers(data, questions),
          usage: { input_tokens: usage.input_tokens, output_tokens: usage.output_tokens },
        };
      }
      return toResponse(data, questions, response.headers.get('x-request-id'));
    });
  }

  /** The endpoint and body: images and tool calls go to `/v1/decisions`, the rest to `/v1/systemone`. */
  request(state: State, questions: Record<string, Question>): [string, Record<string, unknown>] {
    const body = this.payload(state, questions);
    if (hasMedia(body.state)) {
      if (this.grounding !== undefined) throw new Error('Levanto grounding works on text only, not with images.');
      if (this.reasoning === 'auto' || this.reasoning === 'on') {
        console.warn('Levanto reasoning works on text only: answering without it.');
      }
      return ['/v1/decisions', decisions.requestBody(this.model, state, questions, true)];
    }
    if (
      decisions.hasToolCalls(state) &&
      (this.reasoning === undefined || this.reasoning === 'off') &&
      this.grounding === undefined &&
      decisions.fits(questions, false)
    ) {
      return ['/v1/decisions', decisions.requestBody(this.model, state, questions, false)];
    }
    return ['/v1/systemone', body];
  }

  /** The request body for `/v1/systemone`. */
  payload(state: State, questions: Record<string, Question>): Record<string, unknown> {
    const ids = Object.keys(questions);
    if (ids.length === 0) throw new Error('Ask at least one question.');
    for (const id of ids) {
      if (questions[id].type === 'box') throw new Error(`Levanto doesn't answer box questions yet (question "${id}").`);
    }
    const body: Record<string, unknown> = { model: this.model, state: serializeState(state), questions };
    const options: Record<string, unknown> = {};
    if (this.reasoning !== undefined) options.reasoning = this.reasoning;
    if (this.grounding !== undefined) options.grounding = this.grounding;
    if (Object.keys(options).length > 0) body.provider = { options: { levanto: options } };
    return body;
  }
}

/** Retry connection errors, 429, 502 and 503; stop on everything else, timeouts included. */
export function stopUnlessRetryable(error: unknown): void {
  if (error instanceof LevantoAPIError) {
    if (!RETRY_STATUS.has(error.status)) throw error;
    return;
  }
  const name = (error as { name?: string })?.name;
  if (name === 'AbortError' || name === 'TimeoutError') throw error;
}

/** LangChain messages anywhere in the state become `{ role, content }` JSON. */
export function serializeState(state: State): unknown {
  if (state === null || typeof state === 'number' || typeof state === 'boolean' || state === undefined) {
    throw new TypeError('State must be a string, a JSON object or array, or LangChain messages.');
  }
  return serialize(state);
}

const ROLES: Record<string, string> = { human: 'user', ai: 'assistant', system: 'system', tool: 'tool', developer: 'developer' };

function serialize(value: unknown): unknown {
  if (BaseMessage.isInstance(value)) {
    const out: Record<string, unknown> = { role: ROLES[value.type] ?? value.type, content: value.content };
    const toolCalls = (value as { tool_calls?: unknown[] }).tool_calls;
    if (toolCalls?.length) out.tool_calls = toolCalls;
    if (value.type === 'tool') out.tool_call_id = (value as { tool_call_id?: string }).tool_call_id;
    return out;
  }
  if (Array.isArray(value)) return value.map(serialize);
  if (value instanceof Date) return value.toISOString();
  if (value !== null && typeof value === 'object') {
    return Object.fromEntries(Object.entries(value).map(([k, v]) => [k, serialize(v)]));
  }
  return value === undefined ? null : value;
}

function hasMedia(value: unknown): boolean {
  if (Array.isArray(value)) return value.some(hasMedia);
  if (value !== null && typeof value === 'object') {
    const record = value as Record<string, unknown>;
    if (
      typeof record.type === 'string' &&
      decisions.MEDIA_TYPES.has(record.type) &&
      ['base64', 'url', 'data', 'file_id', 'image_url', 'source_type'].some(k => k in record)
    ) {
      return true;
    }
    return Object.values(record).some(hasMedia);
  }
  return false;
}

export function toError(status: number, text: string): LevantoAPIError {
  let message = text || 'request failed';
  let code: string | undefined;
  try {
    const data = JSON.parse(text) as Record<string, unknown>;
    if (typeof data.detail === 'string') message = data.detail;
    else if (Array.isArray(data.detail)) {
      message = data.detail.map(d => (d && typeof d === 'object' && 'msg' in d ? String(d.msg) : String(d))).join('; ');
    } else if (typeof (data.error as { message?: unknown })?.message === 'string') message = (data.error as { message: string }).message;
    else if (typeof data.message === 'string') message = data.message;
    else if (typeof data.title === 'string') message = data.title;
    if (typeof data.code === 'string') code = data.code;
  } catch {
    // not JSON: keep the text
  }
  return new LevantoAPIError(status, message, code);
}

function toResponse(data: Record<string, any>, questions: Record<string, Question>, requestId: string | null): ClassifierResponse {
  const raw = (data.answers ?? {}) as Record<string, Record<string, any>>;
  const answers: Record<string, unknown> = {};
  for (const [id, question] of Object.entries(questions)) {
    const answer = raw[id];
    if (!answer || typeof answer !== 'object') throw new LevantoAPIError(200, `Levanto returned no answer for question "${id}".`);
    const out = { ...answer };
    if ((out.type === 'choice' || out.type === 'score') && typeof out.confidence !== 'number' && out.probabilities) {
      // The API leaves confidence out on some answers: use the top probability, as it does.
      out.confidence = Math.max(0, ...Object.values(out.probabilities as Record<string, number>));
    }
    if (out.type === 'score' && !out.legend && question.type === 'score') {
      out.legend = Object.fromEntries(question.criteria.map((level, i) => [String(i), level]));
    }
    answers[id] = out;
  }
  return parseClassifierResponse({
    model: data.model ?? 'sage-latest',
    answers,
    usage_metadata: data.usage ?? null,
    requestId,
  });
}
