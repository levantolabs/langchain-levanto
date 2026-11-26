# langchain-levanto

Levanto for LangChain: Sage decisions and Levanto's LLMs.

| Language | Package | Folder |
|---|---|---|
| Python | [`langchain-levanto`](https://pypi.org/project/langchain-levanto/) | [`python/`](python) |
| JavaScript | [`@levanto/langchain`](https://www.npmjs.com/package/@levanto/langchain) | [`js/`](js) |

Docs: https://docs.levanto.ai/integrations/langchain

## Releasing

- Python: bump `python/pyproject.toml` and `python/CHANGELOG.md`, then push a tag `py-v<version>`.
- JavaScript: bump `js/package.json` and `js/CHANGELOG.md`, then push a tag `js-v<version>`.

GitHub Actions publishes both through trusted publishing, with provenance.

MIT licence.
