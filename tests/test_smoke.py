import json
from pathlib import Path

import pandas as pd

from carte.llm import ScriptedLLM
from carte.runner import run_dataset
from carte.settings import build_config

ROOT = Path(__file__).resolve().parents[1]


def _step(action, args=None, thought="t"):
    return (
        f"Thought: {thought}\nAction: {action}\nAction Input: {json.dumps(args or {})}"
    )


SPECS = [
    {"combine": "mean", "pool": "pool_full"},
    {"combine": "median", "pool": "pool_full"},
    {"combine": "trimmed_mean", "pool": "pool_full", "trim_pct": 0.2},
    {"combine": "dba", "pool": "pool_full"},
    {"combine": "mean", "models": ["ARIMA", "ETS"]},
    {"combine": "mean", "models": ["THETA", "rf", "catboost"]},
    {"combine": "median", "models": ["ARIMA", "ETS", "THETA"]},
    {"combine": "median", "models": ["rf", "catboost", "CWT_rf"]},
    {
        "combine": "trimmed_mean",
        "models": ["DWT_rf", "FT_rf", "CWT_catboost"],
        "trim_pct": 0.2,
    },
    {"combine": "mean", "models": ["DWT_catboost", "FT_catboost", "ONLY_CWT_catboost"]},
    {"combine": "mean", "models": ["ONLY_CWT_rf", "ONLY_DWT_catboost", "ONLY_DWT_rf"]},
    {
        "combine": "mean",
        "models": [
            "ONLY_FT_catboost",
            "ONLY_FT_rf",
            "NaiveSeasonal",
            "NaiveMovingAverage",
        ],
    },
]


def test_full_cycle_with_scripted_agent(tmp_path):
    llm = ScriptedLLM(
        [
            _step("evaluate_strategy", {"strategy": spec}, f"smoke {i}")
            for i, spec in enumerate(SPECS)
        ]
    )
    result = run_dataset(
        dataset="ETTH1",
        config=build_config(),
        data_dir=str(ROOT / "data"),
        output_dir=str(tmp_path),
        experiment="smoke",
        indices=[0],
        fresh=True,
        client=llm,
        verbose=False,
    )

    assert result["n_ok"] == 1
    assert result["n_failed"] == 0
    assert result["outcomes"][0].react.iterations_used == 12
    assert result["outcomes"][0].react.stop_reason == "scoring_budget_exhausted"

    frame = pd.read_csv(result["csv_path"], sep=";")
    assert len(frame) == 1
    assert frame.loc[0, "dataset_index"] == 0
    assert pd.notna(frame.loc[0, "smape"])
    assert (tmp_path / "smoke" / "agent_summary_ETTH1.json").exists()
