# Changelog

## 0.4.0 (2026-11-30)

- `LevantoDecideTool.decide_batch` (and `adecide_batch`): many decisions in one `POST /decide/batch` request. Each group has one content (text, an image, or items to sort) and its questions, of any kind. Returns one result per group, in order.
- `LevantoExtractTool.extract_batch` (and `aextract_batch`): the same fields from up to 64 documents in one `POST /v1/extract/batch` request, instead of one request per document. Returns one result per document, in order.

## 0.3.1 (2026-11-29)

- Fix: assistant text in a conversation is sent to `/v1/decisions` as `output_text`. 0.3.0 sent `input_text`, which the API rejects, so the guard and router middleware failed whenever the agent wrote text next to a tool call. Whitespace-only assistant text is skipped.

## 0.3.0 (2026-11-29)

- `LevantoDecisionModel` reads images: a state with an image or with tool calls goes to `POST /v1/decisions` instead of raising, so `AutoModeMiddleware` and `ModelRouterMiddleware` work on conversations with images. Text and JSON stay on `/v1/systemone`.
- `LevantoReranker`: Sage sort as a document compressor.
- `LevantoDecideTool`: yes/no, choice, scale, tags and sort as an agent tool.
- `LevantoExtractTool` lists the `datetime` type.

## 0.2.0 (2026-11-27)

- `LevantoExtractTool`: Sage extraction as a LangChain tool. Fix the fields, or let the agent choose them. Returns the values and, per field, the source text and probability; the full response is the tool message's artifact.

## 0.1.0

First release.
