"""Command-line interface for the hurricane trajectory project."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from hurricane_rnn.data import DEFAULT_DATA_PATH
from hurricane_rnn.training import dataset_description, evaluate_baseline, train_lstm


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    describe_parser = subparsers.add_parser("describe", help="summarize the source dataset")
    _add_data_argument(describe_parser)

    baseline_parser = subparsers.add_parser(
        "evaluate-baseline",
        help="evaluate persistence on the chronological test split",
    )
    _add_data_argument(baseline_parser)
    _add_sequence_argument(baseline_parser)

    train_parser = subparsers.add_parser("train-lstm", help="train the optional TensorFlow LSTM")
    _add_data_argument(train_parser)
    _add_sequence_argument(train_parser)
    train_parser.add_argument("--output-dir", type=Path, default=Path("artifacts/lstm"))
    train_parser.add_argument("--epochs", type=int, default=100)
    train_parser.add_argument("--batch-size", type=int, default=256)
    train_parser.add_argument("--patience", type=int, default=10)
    train_parser.add_argument("--learning-rate", type=float, default=1e-3)
    train_parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "describe":
        report = dataset_description(args.data)
    elif args.command == "evaluate-baseline":
        report = evaluate_baseline(args.data, args.sequence_length)
    elif args.command == "train-lstm":
        report = train_lstm(
            data_path=args.data,
            output_dir=args.output_dir,
            sequence_length=args.sequence_length,
            epochs=args.epochs,
            batch_size=args.batch_size,
            patience=args.patience,
            learning_rate=args.learning_rate,
            seed=args.seed,
        )
    else:  # pragma: no cover - argparse rejects unsupported values
        raise ValueError(f"Unsupported command: {args.command}")
    _print_json(report)


def _add_data_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)


def _add_sequence_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--sequence-length", type=int, default=12)


def _print_json(report: dict[str, Any]) -> None:
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
