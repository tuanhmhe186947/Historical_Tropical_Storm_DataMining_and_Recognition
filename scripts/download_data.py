"""Download the historical storm CSV used by the example pipeline."""

from __future__ import annotations

import argparse
import shutil
import urllib.request
from pathlib import Path

DEFAULT_URL = "https://dq-content.s3.amazonaws.com/251/storm_data.csv"
DEFAULT_OUTPUT = Path("data/raw/historical_tropical_storm.csv")


def download(url: str, output: Path, overwrite: bool = False) -> None:
    """Download *url* to *output* unless a local copy already exists."""
    if output.exists() and not overwrite:
        raise FileExistsError(f"{output} already exists; pass --overwrite to replace it")

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = output.with_suffix(f"{output.suffix}.part")
    try:
        with urllib.request.urlopen(url, timeout=60) as response:  # noqa: S310
            with temporary_output.open("wb") as destination:
                shutil.copyfileobj(response, destination)
        temporary_output.replace(output)
    finally:
        temporary_output.unlink(missing_ok=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    download(args.url, args.output, args.overwrite)
    print(f"Downloaded {args.output}")


if __name__ == "__main__":
    main()
