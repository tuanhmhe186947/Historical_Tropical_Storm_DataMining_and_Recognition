# Hurricane Trajectory Forecasting with RNNs

This repository is a reproducible AI Science and Data Mining project for
next-step tropical-storm trajectory forecasting. It replaces the original
notebook-only experiment with a tested Python package, an honest persistence
baseline, a chronological storm-level split, and an optional TensorFlow LSTM.

The model predicts the next latitude and longitude displacement from the
previous 12 observations. Evaluation is reported as geographic error in
kilometres, which is easier to interpret than regression error on arbitrary
grid identifiers.

## Why this revision matters

The legacy notebook flattened padded storms into one long array. That created
training windows across storm boundaries and padding blocks. It also fitted a
separate scaler for every storm, which leaks information from each full storm
trajectory and cannot work for a previously unseen storm.

The revised pipeline:

- keeps every sequence inside one storm;
- sorts observations by UTC timestamp;
- treats pressure value `0` as missing while preserving an availability flag;
- computes motion features with radian-based geographic formulas;
- splits storms chronologically into train, validation, and test sets;
- reports a persistence baseline before training an LSTM;
- keeps raw data and generated models out of Git.

See [docs/methodology.md](docs/methodology.md) for the modelling details and
[docs/project-audit.md](docs/project-audit.md) for the legacy audit.

## Project layout

```text
.
|-- data/
|   |-- raw/                      # local CSV, ignored by Git
|   `-- README.md
|-- docs/
|-- notebooks/
|   |-- 01_exploration.ipynb
|   `-- legacy/
|-- scripts/
|   `-- download_data.py
|-- src/hurricane_rnn/
|-- tests/
|-- .github/workflows/ci.yml
`-- pyproject.toml
```

## Setup

Install the package and development tools with `uv`:

```bash
uv sync --extra dev
```

Place the source CSV at `data/raw/historical_tropical_storm.csv`, or download
the public course mirror:

```bash
uv run python scripts/download_data.py
```

The raw CSV is intentionally ignored by Git. Review the source terms before
redistributing it. More information is in [data/README.md](data/README.md).

## Run the pipeline

Describe the dataset:

```bash
uv run hurricane-rnn describe
```

Evaluate the required persistence baseline:

```bash
uv run hurricane-rnn evaluate-baseline
```

Install the optional training dependency and train an LSTM:

```bash
uv sync --extra dev --extra train
uv run hurricane-rnn train-lstm --epochs 100
```

The trained Keras model, normalizers, and JSON report are written to
`artifacts/lstm/`, which is ignored by Git.

## Quality checks

```bash
uv run ruff check .
uv run pytest
```

The GitHub Actions workflow runs the same checks without requiring the raw
dataset or TensorFlow.

## Scope and limitations

This is an educational forecasting pipeline, not an operational hurricane
forecasting system. It uses historical track observations only. It does not
include atmospheric fields, ensemble forecasts, land interaction, or the
domain validation required for safety-critical use.

## License

Project code is available under the MIT License. Dataset terms are separate.
