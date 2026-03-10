# Repository Guidelines

## Project Structure & Module Organization
`main.py` exposes the FastAPI entry point. Core trading logic lives in `core/agents/` and shared domain models live in `core/models/`. Interface contracts are defined in `ports/`, with concrete integrations under `adapters/` for broker, database, LLM, market data, and storage concerns. Operational scripts live in `scripts/`, longer-form design notes in `docs/`, and generated or persistent artifacts in `storage/`. Treat `storage/writeups/` and `storage/memory/` as outputs, not hand-edited source.

## Build, Test, and Development Commands
Create an environment and install dependencies with `python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`.
Run the API locally with `python main.py` or `uvicorn main:app --reload`.
Start PostgreSQL with pgvector support using `docker compose up -d db`.
Run workflow checks directly from `scripts/`, for example:
- `python scripts/test_workflow.py` exercises the multi-agent path.
- `python scripts/test_alpaca.py` or `python scripts/test_vertex.py` validates external adapters.
- `python scripts/run_backtest_2025.py` runs the backtest flow described in `docs/BACKTEST_STRATEGY.md`.

## Coding Style & Naming Conventions
Follow existing Python style: 4-space indentation, `snake_case` for functions/modules, `PascalCase` for classes, and explicit type hints on public methods. Keep port interfaces narrow and adapter implementations isolated by concern. Prefer Pydantic models for structured payloads and SQLAlchemy models only in database adapters. There is no committed formatter config yet; use `black`-compatible formatting and keep imports grouped consistently.

## Testing Guidelines
This repository currently uses script-based integration tests rather than a dedicated `tests/` package. Add new validation scripts under `scripts/` with names like `test_<area>.py`. Keep tests focused on one adapter or workflow and document required environment variables in the script header or PR. Before opening a PR, run the relevant script tests plus a quick API smoke test against `/` and `/test-storage`.

## Commit & Pull Request Guidelines
Git history is minimal (`Initial commit`), so use short, imperative commit subjects such as `Add Yahoo Finance fallback handling`. Keep the subject under 72 characters and separate unrelated changes into distinct commits. PRs should include a concise summary, impacted modules, required env/config changes, and evidence of validation. Include sample output or screenshots when changing API behavior, backtest output, or generated writeups.

## Security & Configuration Tips
Copy `.env.example` to `.env` and keep secrets out of version control. Do not commit live credentials, service-account JSON files, or generated market data with sensitive content. Review changes to `docker-compose.yml`, `.env.example`, and adapter code carefully because they affect external services and local persistence.
