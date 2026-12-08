# Results

## `reference/`

- `carte/<DATASET>.csv`: CARTE result used in the thesis, the mean of ten runs.
- `metrics.csv`: per-series SMAPE and POCID for the 19 individual models, the five
  combination baselines and CARTE.
- `summary.csv`: per-dataset means and the `MEAN_7` and `ALL_680` aggregates, with
  SMAPE and POCID ranks. The `kind` column separates `individual`, `baseline` and
  `carte`.

The 19 individual models and the five baselines are read from
`data/forecasts/`. Rebuild these files with:

```
python summarize.py
```

## `runs/`

New CARTE runs written by `run.py`. Each run name creates one folder:

```
runs/carte/<DATASET>.csv
runs/carte/agent_summary_<DATASET>.json
runs/carte/llm_artifacts/<DATASET>/dataset_<N>.json
```

The CSV has one row per series. The artifact JSON stores the prompt trace, the
attempt history, the validation scores, the final decision and the test metrics.
