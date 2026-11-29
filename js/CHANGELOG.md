# Changelog

## 0.3.0 (unreleased)

- `LevantoDecisionModel` reads images: a state with an image or with tool calls goes to `POST /v1/decisions` instead of throwing, so `autoModeMiddleware` and `modelRouterMiddleware` work on conversations with images. Text and JSON stay on `/v1/systemone`.
- `LevantoReranker`: Sage sort as a document compressor.
- `LevantoDecideTool`: yes/no, choice, scale, tags and sort as an agent tool.
- `LevantoExtractTool` lists the `datetime` type.

## 0.2.0 (2026-11-27)

- `LevantoExtractTool`: Sage extraction as a LangChain tool. Fix the fields, or let the agent choose them. Returns the values and, per field, the source text and probability; the full response is the tool message's artifact.

## 0.1.0

First release.
