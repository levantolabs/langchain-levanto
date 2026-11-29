import { Document, type DocumentInterface } from '@langchain/core/documents';
import { BaseDocumentCompressor } from '@langchain/core/retrievers/document_compressors';
import { AsyncCaller, type AsyncCallerParams } from '@langchain/core/utils/async_caller';
import { getEnvironmentVariable } from '@langchain/core/utils/env';
import { stopUnlessRetryable } from './decision_models.js';
import { postJson, type Http } from './http.js';
import { DEFAULT_BASE_URL } from './version.js';

export const MAX_DOCUMENTS = 120;

export interface LevantoRerankerFields extends AsyncCallerParams {
  /** How many documents to keep. Defaults to 3; `null` keeps them all, reordered. */
  topN?: number | null;
  /** The order wanted; `{query}` is replaced by the query. */
  instructions?: string;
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
 * Reorder documents by relevance to the query with Sage sort.
 *
 * Keeps the `topN` most relevant, each with `metadata.rank` (1 is the most relevant). Sorts 2
 * to 120 documents per call. Use it as the `baseCompressor` of a `ContextualCompressionRetriever`.
 *
 * @example
 * ```ts
 * const best = await new LevantoReranker({ topN: 3 }).compressDocuments(docs, 'What is the capital of France?');
 * ```
 */
export class LevantoReranker extends BaseDocumentCompressor {
  readonly topN: number | null;
  readonly instructions: string;
  protected declare http: Http;

  constructor(fields: LevantoRerankerFields = {}) {
    super();
    const apiKey = (fields.apiKey ?? getEnvironmentVariable('LEVANTO_API_KEY') ?? '').trim();
    if (!apiKey) throw new Error('Levanto API key is required. Pass `apiKey` or set `LEVANTO_API_KEY`.');
    this.topN = fields.topN === undefined ? 3 : fields.topN;
    this.instructions = fields.instructions ?? 'Most relevant to this query first: {query}';
    const http: Http = {
      baseUrl: (fields.baseUrl ?? (getEnvironmentVariable('LEVANTO_BASE_URL') || DEFAULT_BASE_URL)).replace(/\/+$/, ''),
      apiKey,
      timeout: fields.timeout ?? 30_000,
      caller: new AsyncCaller({ maxRetries: 2, onFailedAttempt: stopUnlessRetryable, ...fields }),
      fetchImpl: fields.fetch ?? ((input, init) => globalThis.fetch(input, init)),
    };
    Object.defineProperty(this, 'http', { value: http, enumerable: false });
  }

  async compressDocuments(documents: DocumentInterface[], query: string): Promise<DocumentInterface[]> {
    if (documents.length < 2) return this.ranked(documents, documents.map((_, i) => i));
    if (documents.length > MAX_DOCUMENTS) {
      throw new Error(`LevantoReranker sorts up to ${MAX_DOCUMENTS} documents per call (got ${documents.length}).`);
    }
    const data = await postJson(this.http, '/decide', {
      content: { kind: 'list', value: documents.map((d, i) => ({ id: String(i), content: d.pageContent })) },
      question: { kind: 'sort', id: 'rerank', instructions: this.instructions.replaceAll('{query}', query) },
    });
    return this.ranked(documents, order(data, documents.length));
  }

  private ranked(documents: DocumentInterface[], positions: number[]): DocumentInterface[] {
    const keep = this.topN === null ? positions : positions.slice(0, this.topN);
    return keep.map(
      (i, n) => new Document({ pageContent: documents[i].pageContent, metadata: { ...documents[i].metadata, rank: n + 1 }, id: documents[i].id }),
    );
  }
}

/** Positions from most to least relevant; any id Sage leaves out goes last, in input order. */
function order(data: any, n: number): number[] {
  const sorted: unknown[] = data?.result?.sorted ?? [];
  const seen = new Set<number>();
  for (const id of sorted) {
    const i = Number(id);
    if (Number.isInteger(i) && i >= 0 && i < n) seen.add(i);
  }
  return [...seen, ...Array.from({ length: n }, (_, i) => i).filter(i => !seen.has(i))];
}
