#!/usr/bin/env python3
"""Build the reference metrics for CARTE, the 19 models and the baselines."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from carte.settings import BASELINES, DATASETS, DISPLAY_NAMES, MODELS  # noqa: E402


def _last_test_row(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["dataset_index"] = frame["dataset_index"].astype(int)
    frame["final_test"] = pd.to_datetime(frame["final_test"])
    frame = frame.sort_values(["dataset_index", "final_test"])
    return frame.drop_duplicates("dataset_index", keep="last")


def _read_model(path: Path, dataset: str, method: str, kind: str) -> pd.DataFrame:
    frame = pd.read_csv(path, sep=";")
    frame = _last_test_row(frame)
    return pd.DataFrame(
        {
            "dataset": dataset,
            "dataset_index": frame["dataset_index"].astype(int),
            "method": method,
            "kind": kind,
            "smape": pd.to_numeric(frame["smape"], errors="coerce") * 100.0,
            "pocid": pd.to_numeric(frame["pocid"], errors="coerce"),
        }
    )


def _read_carte(path: Path, dataset: str) -> pd.DataFrame:
    frame = pd.read_csv(path, sep=";")
    return pd.DataFrame(
        {
            "dataset": dataset,
            "dataset_index": frame["dataset_index"].astype(int),
            "method": "CARTE",
            "kind": "carte",
            "smape": pd.to_numeric(frame["smape"], errors="coerce") * 100.0,
            "pocid": pd.to_numeric(frame["pocid"], errors="coerce"),
        }
    )


def build_metrics(data_dir: Path, reference_dir: Path) -> pd.DataFrame:
    rows = []
    for dataset in DATASETS:
        for model in MODELS:
            path = data_dir / "forecasts" / model / "normal" / f"{dataset}.csv"
            rows.append(
                _read_model(
                    path, dataset, DISPLAY_NAMES.get(model, model), "individual"
                )
            )
        for baseline in BASELINES:
            path = data_dir / "forecasts" / baseline / f"{dataset}.csv"
            rows.append(
                _read_model(
                    path, dataset, DISPLAY_NAMES.get(baseline, baseline), "baseline"
                )
            )
        rows.append(_read_carte(reference_dir / "carte" / f"{dataset}.csv", dataset))
    return pd.concat(rows, ignore_index=True)


def build_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    grouped = metrics.groupby(["dataset", "method", "kind"], as_index=False).agg(
        n_series=("smape", "size"),
        smape_mean=("smape", "mean"),
        pocid_mean=("pocid", "mean"),
    )

    frames = [grouped]
    for label, group in (
        (
            "MEAN_7",
            grouped.groupby(["method", "kind"], as_index=False).agg(
                n_series=("n_series", "size"),
                smape_mean=("smape_mean", "mean"),
                pocid_mean=("pocid_mean", "mean"),
            ),
        ),
        (
            "ALL_680",
            metrics.groupby(["method", "kind"], as_index=False).agg(
                n_series=("smape", "size"),
                smape_mean=("smape", "mean"),
                pocid_mean=("pocid", "mean"),
            ),
        ),
    ):
        group = group.copy()
        group.insert(0, "dataset", label)
        frames.append(group)

    summary = pd.concat(frames, ignore_index=True)
    summary["smape_rank"] = summary.groupby("dataset")["smape_mean"].rank(method="min")
    summary["pocid_rank"] = summary.groupby("dataset")["pocid_mean"].rank(
        method="min", ascending=False
    )
    return summary.sort_values(["dataset", "smape_rank", "method"]).reset_index(
        drop=True
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Build CARTE reference metrics.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument(
        "--reference-dir", type=Path, default=ROOT / "results" / "reference"
    )
    args = parser.parse_args()

    metrics = build_metrics(args.data_dir, args.reference_dir)
    summary = build_summary(metrics)

    args.reference_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(args.reference_dir / "metrics.csv", index=False)
    summary.to_csv(args.reference_dir / "summary.csv", index=False)

    print(f"metrics: {args.reference_dir / 'metrics.csv'}")
    print(f"summary: {args.reference_dir / 'summary.csv'}")
    print(
        summary[summary["dataset"] == "ALL_680"]
        .sort_values("smape_rank")
        .head(10)
        .to_string(index=False)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
