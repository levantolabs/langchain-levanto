import { getEnvironmentVariable } from '@langchain/core/utils/env';
import { ChatOpenAI, type ChatOpenAIFields } from '@langchain/openai';
import { DEFAULT_BASE_URL, USER_AGENT } from './version.js';

export type LevantoTarget = 'economy' | 'balanced' | 'quality';

export interface ChatLevantoFields extends Omit<ChatOpenAIFields, 'apiKey' | 'openAIApiKey'> {
  /** Levanto API key. Defaults to the `LEVANTO_API_KEY` environment variable. */
  apiKey?: string;
  /** Defaults to the `LEVANTO_BASE_URL` environment variable, then `https://api.levanto.ai`. */
  baseUrl?: string;
  /** The router's spending target. Without it, the key's router setting applies. */
  target?: LevantoTarget;
  /** Finer router settings, such as `{ cost_quality_tradeoff: 0 }` (0 = best quality, 10 = cheapest). */
  routing?: Record<string, unknown>;
}

/**
 * Levanto's LLMs, through the OpenAI-compatible API at `api.levanto.ai/v1`.
 *
 * `model: 'auto'` (the default) lets the router pick a model per request; any id from
 * `GET /v1/models` pins one. `OPENAI_API_KEY` and `OPENAI_BASE_URL` are never used.
 *
 * @example
 * ```ts
 * const llm = new ChatLevanto({ target: 'economy' });
 * const reply = await llm.invoke('Summarize this ticket in one sentence: ...');
 * reply.response_metadata.model_name; // the model that answered
 * ```
 */
export class ChatLevanto extends ChatOpenAI {
  static lc_name() {
    return 'ChatLevanto';
  }

  lc_namespace = ['langchain_levanto', 'chat_models'];

  get lc_secrets(): Record<string, string> {
    return { apiKey: 'LEVANTO_API_KEY' };
  }

  _llmType() {
    return 'levanto';
  }

  constructor(fields: ChatLevantoFields = {}) {
    const { apiKey: given, baseUrl, target, routing, ...rest } = fields;
    const apiKey = (given ?? getEnvironmentVariable('LEVANTO_API_KEY') ?? '').trim();
    if (!apiKey) throw new Error('Levanto API key is required. Pass `apiKey` or set `LEVANTO_API_KEY`.');
    const base = baseUrl ?? rest.configuration?.baseURL ?? (getEnvironmentVariable('LEVANTO_BASE_URL') || DEFAULT_BASE_URL);
    const modelKwargs: Record<string, unknown> = { ...rest.modelKwargs };
    if (target !== undefined) modelKwargs.target = target;
    if (routing !== undefined) modelKwargs.routing = routing;
    super({
      model: 'auto',
      streamUsage: true,
      ...rest,
      apiKey,
      modelKwargs,
      configuration: {
        ...rest.configuration,
        baseURL: v1(base),
        defaultHeaders: { 'User-Agent': USER_AGENT, ...(rest.configuration?.defaultHeaders as Record<string, string>) },
      },
    });
  }

  getLsParams(options: this['ParsedCallOptions']) {
    return { ...super.getLsParams(options), ls_provider: 'levanto' };
  }
}

function v1(base: string): string {
  const trimmed = base.replace(/\/+$/, '');
  return trimmed.endsWith('/v1') ? trimmed : `${trimmed}/v1`;
}
