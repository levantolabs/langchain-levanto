/** Requests to `POST /v1/decisions` (OpenAI's Decisions shape), for states with images or tool calls. */
import type { Question, State } from '@langchain/core/decisions';
import { BaseMessage } from '@langchain/core/messages';

type Item = Record<string, any>;
type Part = Record<string, any>;

const IMAGE_TYPES = new Set(['image/png', 'image/jpeg', 'image/webp']);
export const MEDIA_TYPES = new Set(['image', 'image_url', 'file', 'audio', 'video', 'input_image', 'input_file', 'input_audio']);
export const MAX_LEVELS = 10;
export const MAX_CHOICES = 255;
export const MAX_CHOICES_WITH_IMAGE = 20;

/** Whether the state holds an assistant tool call or a tool result. */
export function hasToolCalls(state: unknown): boolean {
  if (BaseMessage.isInstance(state)) {
    return state.type === 'tool' || ((state as { tool_calls?: unknown[] }).tool_calls?.length ?? 0) > 0;
  }
  if (Array.isArray(state)) return state.some(hasToolCalls);
  if (state !== null && typeof state === 'object') return Object.values(state).some(hasToolCalls);
  return false;
}

/** Whether `/v1/decisions` takes these questions. */
export function fits(questions: Record<string, Question>, image: boolean): boolean {
  return Object.values(questions).every(q => {
    if (q.type === 'score') return q.criteria.length <= MAX_LEVELS;
    if (q.type === 'choice') return Object.keys(q.criteria).length <= (image ? MAX_CHOICES_WITH_IMAGE : MAX_CHOICES);
    return true;
  });
}

export function requestBody(model: string, state: State, questions: Record<string, Question>, image: boolean): Record<string, unknown> {
  for (const [id, q] of Object.entries(questions)) {
    if (q.type === 'score' && q.criteria.length > MAX_LEVELS) {
      throw new Error(`With an image, Levanto score questions take 2 to ${MAX_LEVELS} levels (question "${id}").`);
    }
    if (q.type === 'choice' && image && Object.keys(q.criteria).length > MAX_CHOICES_WITH_IMAGE) {
      throw new Error(`With an image, Levanto choice questions take 2 to ${MAX_CHOICES_WITH_IMAGE} options (question "${id}").`);
    }
  }
  return {
    model,
    input: oneImage(toInput(state)),
    questions: Object.entries(questions).map(([id, q]) => toQuestion(id, q)),
  };
}

/** The state as conversation items: messages, tool calls and results, other values as user content. */
export function toInput(state: State): Item[] {
  const items: Item[] = [];
  const pending: Part[] = [];
  const flush = () => {
    if (pending.length > 0) items.push({ role: 'user', content: pending.splice(0) });
  };
  const add = (value: unknown) => {
    if (BaseMessage.isInstance(value)) {
      flush();
      items.push(...messageItems(value));
    } else {
      pending.push(...parts(value));
    }
  };

  if (Array.isArray(state)) {
    for (const value of state) add(value);
  } else if (state !== null && typeof state === 'object' && !BaseMessage.isInstance(state)) {
    const rest: Record<string, unknown> = {};
    for (const [key, value] of Object.entries(state)) {
      if (BaseMessage.isInstance(value)) add(value);
      else if (isMessages(value)) value.forEach(add);
      else rest[key] = value;
    }
    flush();
    if (Object.keys(rest).length > 0) add(rest);
  } else {
    add(state);
  }
  flush();
  return items;
}

/** `/v1/decisions` answers as LangChain answers, keyed by question id. */
export function parseAnswers(data: Record<string, any>, questions: Record<string, Question>): Record<string, unknown> {
  const byName = new Map<string, Record<string, any>>();
  for (const a of data.answers ?? []) if (a && typeof a === 'object') byName.set(a.name, a);
  const answers: Record<string, unknown> = {};
  for (const [id, question] of Object.entries(questions)) {
    const raw = byName.get(id);
    if (!raw) continue;
    const probs: { value: unknown; probability: number }[] = raw.probabilities ?? [];
    if (raw.type === 'predicate') answers[id] = { type: 'noul', noul: raw.probability };
    else if (raw.type === 'choice') {
      answers[id] = {
        type: 'choice',
        choice: String(raw.choice),
        confidence: raw.confidence,
        probabilities: Object.fromEntries(probs.map(p => [String(p.value), p.probability])),
      };
    } else if (raw.type === 'score') {
      answers[id] = {
        type: 'score',
        score: raw.score,
        confidence: raw.confidence,
        probabilities: Object.fromEntries(probs.map(p => [String(p.value), p.probability])),
        legend: question.type === 'score' ? Object.fromEntries(question.criteria.map((level, i) => [String(i), level])) : {},
      };
    }
  }
  return answers;
}

// --- state -------------------------------------------------------------------------

function isMessages(value: unknown): value is BaseMessage[] {
  return Array.isArray(value) && value.length > 0 && value.every(v => BaseMessage.isInstance(v));
}

function isMedia(value: unknown): value is Record<string, any> {
  return value !== null && typeof value === 'object' && !Array.isArray(value) && MEDIA_TYPES.has((value as Item).type);
}

function messageItems(message: BaseMessage): Item[] {
  const content = message.content as unknown;
  if (message.type === 'tool') {
    return [{ type: 'function_call_output', call_id: (message as { tool_call_id?: string }).tool_call_id ?? '', output: text(content) }];
  }
  if (message.type === 'ai') {
    const items: Item[] = [];
    const t = text(content, true);
    // Assistant turns take output_text; input_text is a 400 here.
    if (t.trim()) items.push({ role: 'assistant', content: [{ type: 'output_text', text: t }] });
    for (const call of (message as { tool_calls?: { id?: string; name: string; args: unknown }[] }).tool_calls ?? []) {
      items.push({ type: 'function_call', call_id: call.id ?? '', name: call.name, arguments: JSON.stringify(call.args ?? {}) });
    }
    return items;
  }
  if (message.type === 'system' || message.type === 'developer') {
    // These roles take text only.
    return [{ role: message.type, content: [{ type: 'input_text', text: text(content) }] }];
  }
  return [{ role: 'user', content: Array.isArray(content) ? parts(content) : [{ type: 'input_text', text: text(content) }] }];
}

/** Content parts for a user message: text, images, and JSON for anything else. */
function parts(value: unknown): Part[] {
  if (typeof value === 'string') return [{ type: 'input_text', text: value }];
  if (Array.isArray(value) && value.length > 0 && value.every(v => v && typeof v === 'object' && 'type' in v)) {
    return value.flatMap(parts);
  }
  if (isMedia(value)) return [image(value)];
  if (value && typeof value === 'object' && (value as Item).type === 'text' && typeof (value as Item).text === 'string') {
    return [{ type: 'input_text', text: (value as Item).text }];
  }
  const images: Part[] = [];
  const data = pullImages(value, images);
  const objects = Array.isArray(data) ? data.length > 0 && data.every(isObject) : isObject(data);
  return [objects ? { type: 'input_json', data } : { type: 'input_text', text: JSON.stringify(data) }, ...images];
}

function isObject(value: unknown): boolean {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

/** JSON with each media block replaced by "[image]", the images collected in order. */
function pullImages(value: unknown, images: Part[]): unknown {
  if (BaseMessage.isInstance(value)) return pullImages({ role: value.type, content: value.content }, images);
  if (isMedia(value)) {
    images.push(image(value));
    return '[image]';
  }
  if (Array.isArray(value)) return value.map(v => pullImages(v, images));
  if (value instanceof Date) return value.toISOString();
  if (value !== null && typeof value === 'object') {
    return Object.fromEntries(Object.entries(value).map(([k, v]) => [k, pullImages(v, images)]));
  }
  return value === undefined ? null : value;
}

/** A LangChain media block as an `input_image` with a `data:` URI. */
function image(block: Record<string, any>): Part {
  let url: unknown;
  if (block.type === 'image_url') url = typeof block.image_url === 'string' ? block.image_url : block.image_url?.url;
  else if (block.type === 'image' || block.type === 'input_image') {
    const mime = block.mimeType ?? block.mime_type ?? 'image/png';
    const data = block.source_type === 'url' ? undefined : (block.data ?? block.base64);
    const base64 = data instanceof Uint8Array ? Buffer.from(data).toString('base64') : data;
    url = typeof base64 === 'string' && !base64.startsWith('http') ? `data:${mime};base64,${base64}` : (block.url ?? block.image_url ?? data);
  } else {
    throw new Error(`Levanto decisions read images, not ${block.type} content.`);
  }
  if (typeof url !== 'string' || !url.startsWith('data:')) throw new Error('Levanto decisions read images sent as base64 data, not URLs.');
  const mime = url.slice(5).split(';', 1)[0];
  if (!IMAGE_TYPES.has(mime)) throw new Error(`Levanto decisions read PNG, JPEG or WebP images, not ${mime}.`);
  return { type: 'input_image', image_url: url };
}

let warned = false;

/** Sage reads one image per call: keep the last, mark earlier ones as "[image]". */
function oneImage(items: Item[]): Item[] {
  const images = items.flatMap(item => (Array.isArray(item.content) ? item.content : [])).filter(p => p?.type === 'input_image');
  if (images.length > 1) {
    if (!warned) {
      warned = true;
      console.warn('Levanto reads one image per call: earlier images were left out.');
    }
    for (const part of images.slice(0, -1)) {
      delete part.image_url;
      Object.assign(part, { type: 'input_text', text: '[image]' });
    }
  }
  return items;
}

function text(content: unknown, textOnly = false): string {
  if (content == null) return '';
  if (typeof content === 'string') return content;
  if (Array.isArray(content)) {
    const texts = content.filter(b => b?.type === 'text' && typeof b.text === 'string').map(b => b.text as string);
    if (texts.length === content.length || textOnly) return texts.join('\n');
  }
  return JSON.stringify(content);
}

// --- questions ---------------------------------------------------------------------

function toText(value: unknown): string {
  if (typeof value === 'string') return value;
  const images: Part[] = [];
  const data = pullImages(value, images);
  if (images.length > 0) throw new Error('Levanto decisions take images in the state, not in questions.');
  return JSON.stringify(data);
}

function toQuestion(id: string, q: Question): Record<string, unknown> {
  const instructions = q.instructions == null ? '' : toText(q.instructions);
  switch (q.type) {
    case 'noul': {
      const lines = instructions ? [instructions] : [];
      if (q.criteria?.true != null) lines.push(`True when: ${toText(q.criteria.true)}`);
      if (q.criteria?.false != null) lines.push(`False when: ${toText(q.criteria.false)}`);
      return { type: 'predicate', name: id, instructions: lines.join('\n') };
    }
    case 'choice':
      return {
        type: 'choice',
        name: id,
        instructions,
        choices: Object.entries(q.criteria).map(([value, d]) => (d == null ? { value } : { value, description: toText(d) })),
      };
    case 'score':
      return {
        type: 'score',
        name: id,
        instructions,
        levels: q.criteria.map((d, i) => (d == null ? { label: String(i) } : { label: String(i), description: toText(d) })),
      };
    default:
      throw new Error(`Levanto doesn't answer ${q.type} questions (question "${id}").`);
  }
}
