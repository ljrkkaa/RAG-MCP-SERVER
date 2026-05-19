# Repository Guidelines

## Project Structure & Module Organization
Core code lives under `src/`. Use `src/core/` for shared types, settings, tracing, query flow, and response assembly; `src/ingestion/` for chunking, transforms, embeddings, and storage; `src/libs/` for provider adapters such as LLMs, embeddings, rerankers, splitters, loaders, and vector stores; `src/mcp_server/` for MCP tools and protocol handling; and `src/observability/dashboard/` for the Streamlit UI. CLI entry points live in `scripts/` (`ingest.py`, `query.py`, `evaluate.py`, `start_dashboard.py`). Tests are split into `tests/unit`, `tests/integration`, and `tests/e2e`. Runtime config and prompt templates live in `config/`.

## Build, Test, and Development Commands
Install the project with development tools using `pip install -e ".[dev]"`. Run the fast default suite with `pytest`. Filter by scope with `pytest -m unit`, `pytest -m integration`, or `pytest -m e2e`. Skip external-model tests during local iteration with `pytest -m "not llm and not slow"`. Lint with `ruff check src tests` and type-check with `mypy src`. Common local workflows:

- `python scripts/ingest.py --path tests/fixtures/sample_documents/simple.pdf --collection demo`
- `python scripts/query.py --query "RRF 是什么" --collection demo`
- `python scripts/evaluate.py --collection demo`
- `python scripts/start_dashboard.py --port 8501`

## Coding Style & Naming Conventions
Target Python 3.10+, use 4-space indentation, and keep lines within Ruff’s `100`-character limit. Follow existing patterns: modules and functions in `snake_case`, classes in `PascalCase`, constants in `UPPER_SNAKE_CASE`, and tests named `test_*.py`. Prefer type hints and small, focused dataclasses or factory-based adapters, matching files such as `src/core/settings.py` and `src/libs/llm/llm_factory.py`.

## Testing Guidelines
The project uses `pytest` with markers for `unit`, `integration`, `e2e`, `llm`, and `slow`. Add unit tests beside the module’s domain first, then integration coverage when behavior crosses providers, storage, or pipeline boundaries. Use fixtures from `tests/conftest.py` and sample assets from `tests/fixtures/`. Keep test names descriptive, for example `test_create_unknown_provider`.

## Commit & Pull Request Guidelines
Current history uses Conventional Commit style (`feat: ...`), so prefer prefixes such as `feat:`, `fix:`, `refactor:`, and `test:`. PRs should explain the user-visible change, list verification commands run, note any config or prompt-file updates, and link the relevant issue. Include screenshots when changing `src/observability/dashboard/` pages.

## Security & Configuration Tips
Treat `config/settings.yaml` as local configuration: do not commit real API keys or service endpoints. Use `config/test_credentials.yaml.example` as a template for test-only secrets, and keep generated data under local `data/` paths rather than hard-coded absolute locations.

- 拒绝硬编码的降级实现、拒绝没有泛化性的实现、拒绝case-specific的实现。规则层只做格式、安全、结构和一致性校验。
- 更改 retrieval/rerank/query planning/prompt 前必须先写泛化性说明。