import type { AsyncCaller } from '@langchain/core/utils/async_caller';
import { toError } from './decision_models.js';
import { USER_AGENT } from './version.js';

export interface Http {
  baseUrl: string;
  apiKey: string;
  timeout: number;
  caller: AsyncCaller;
  fetchImpl: typeof fetch;
}

/** POST JSON to a Levanto path, with the caller's retries and a per-request timeout. */
export function postJson(http: Http, path: string, payload: unknown, signal?: AbortSignal): Promise<any> {
  const body = JSON.stringify(payload);
  return http.caller.callWithOptions({ signal }, async () => {
    const timeout = AbortSignal.timeout(http.timeout);
    const response = await http.fetchImpl(`${http.baseUrl}${path}`, {
      method: 'POST',
      headers: { Authorization: `Bearer ${http.apiKey}`, 'Content-Type': 'application/json', 'User-Agent': USER_AGENT },
      body,
      signal: signal ? AbortSignal.any([signal, timeout]) : timeout,
    });
    const text = await response.text();
    if (!response.ok) throw toError(response.status, text);
    return JSON.parse(text);
  });
}
