# Contributing

## Development setup

```bash
uv sync --extra dev
uv run ruff check .
uv run pytest
```

## Pull requests

- Keep raw datasets, trained models, and notebook outputs out of Git.
- Add or update tests for changes to feature engineering or sequence logic.
- Report the persistence baseline alongside learned-model metrics.
- Document any change to split policy or target definition.
