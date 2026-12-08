#!/usr/bin/env python3
"""Command line entry point for CARTE."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from carte.runner import run_dataset  # noqa: E402
from carte.settings import DATASETS, build_config  # noqa: E402


def main() -> int:
    os.environ.setdefault("OLLAMA_NUM_CTX", "16384")
    parser = argparse.ArgumentParser(description="Run CARTE on one dataset.")
    parser.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    parser.add_argument("--model", default="gpt-oss:20b")
    parser.add_argument("--host", default="http://127.0.0.1:11434")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "runs")
    parser.add_argument("--run-name", default="carte")
    parser.add_argument("--series", nargs="+", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--fresh", action="store_true", help="replace existing output for this dataset"
    )
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    config = build_config(
        model=args.model,
        host=args.host,
        seed=args.seed,
    )

    try:
        result = run_dataset(
            dataset=args.dataset,
            config=config,
            data_dir=str(args.data_dir),
            output_dir=str(args.output_dir),
            experiment=args.run_name,
            indices=args.series,
            limit=args.limit,
            fresh=args.fresh,
            verbose=not args.quiet,
        )
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0 if result["n_failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
