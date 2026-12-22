# Second Brain

Local-first knowledge and decision engine. One `core/` engine with two front ends: an MCP server (Claude subscription) and a FastAPI/pywebview app (user's own Anthropic key).

## Layout
- `core/`: engine. Never imports from `api/` or `mcp_server/`.
  - `config.py` paths and settings; `storage.py` SQLite/FTS5; `parsers.py`; `ingestor.py` scan and watch; `tagging.py`
  - `ai_adapter.py` providers, router, keys; `schemas.py` and `workflows.py`; `briefs.py`
- `mcp_server/server.py`, `api/`: thin adapters over `core/`
- `ui/`: static HTML/CSS/ES modules. No build step, no CDN.
- `app_desktop.py` launcher; `second_brain.spec` PyInstaller; `scripts/smoke_test.py`
- `tests/`: one file per module; `tests/fixtures/vault/` is synthetic

## Commands
    python -m pip install -e ".[dev]"
    python -m pytest -q                         # everything
    python -m pytest tests/test_ingestor.py -q  # one module
    ruff check . && ruff format --check .
    python scripts/smoke_test.py                # MCP + API end to end
    python app_desktop.py --browser             # omit --browser for the native window
    python -m mcp_server                        # MCP over stdio
    pyinstaller second_brain.spec --noconfirm

## Rules
- Get paths from `core/config.py`; never hardcode one. `SECOND_BRAIN_DATA_DIR` overrides the data folder.
- All SQL lives in `storage.py`. Change the schema with a new migration; never edit an old one.
- Build FTS5 queries with `build_match_query()`; never pass raw text to MATCH.
- Check `stop_reason` before parsing model output. Send schemas via `output_config.format`, not the SDK's `output_format=`.
- Never send `temperature`, a thinking budget or a forced `tool_choice`; these models reject them.
- Workflow schemas: no dict fields or recursion; use `Literal` for small ranges.
- MCP tools raise `ToolError` for expected failures. Never print to stdout.
- API keys live in the OS keyring only, never in logs, settings, responses or tests.
- Logs never contain file names, queries or document text. Send Claude paths relative to the watched folder, never absolute.
- No network calls except to Anthropic, and only once a key is saved.
- Tests never touch the network, real keyring or real data folder.
- This repo is public: commit no real notes, databases or briefs.

## Working style
- Run full test suites, fixture parsing and edge-case audits in a subagent that reports only failures.
- A milestone is done when pytest and the smoke test pass.
