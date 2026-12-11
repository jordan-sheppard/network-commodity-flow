.PHONY: sync test lint format typecheck check

# Sync project build (use after adding/removing dependencies, changing pyproject.toml)
sync:
	uv sync

# Run unit tests
test:
	uv run pytest -q tests/unit

# Check all python files for following formatting standards
lint:
	uv run ruff check .
	uv run ruff format --check .

# Reformat any python files with auto-fixable problems
format:
	uv run ruff check --fix .
	uv run ruff format .

# Check that all python code is consistent with declared types
typecheck:
	uv run mypy src

# Everything that must pass before a commit is considered done.
check: lint typecheck test
