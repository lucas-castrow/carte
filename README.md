# CARTE

CARTE (Context-Aware Reasoning for Time-series Ensembles) combines forecasts with a
language-model agent. For each series, the agent proposes and backtests combination
strategies on three validation windows. A deterministic final step keeps the best
validation strategy or replaces it with a candidate closer to the seasonal naive
reference.

This repository contains the fixed configuration used in the reported results, the
19 base models, the five combination baselines, the seven datasets, and the reference
metrics.

## Layout

```
carte/
├── run.py                  # run CARTE on one dataset
├── run_all.sh              # run all seven datasets
├── summarize.py            # rebuild the reference metrics
├── src/carte/              # CARTE package
├── data/
│   ├── series/             # seven .tsf files
│   └── forecasts/          # 19 models + mean, median, DBA, ADE, FFORMA
├── results/
│   ├── reference/          # CARTE results and metrics for all methods
│   └── runs/               # new runs
└── tests/                  # no GPU or model required
```

## Installation

```
python -m pip install -r requirements.txt
python -m pip install -e .
```

The full method uses `statsmodels` (STL, ADF, KPSS), `xgboost` (pooled meta-model),
`tslearn` (DBA) and `pycatch22` (features). Without them the code falls back to
simpler variants, so install the full set to reproduce the reported configuration.

## Running

Start Ollama and pull the model used in the results:

```
ollama serve
ollama pull gpt-oss:20b
```

Run one dataset:

```
python run.py --dataset ANP_MONTHLY
```

Run all seven datasets in sequence:

```
bash run_all.sh
```

Run a small subset:

```
python run.py --dataset ETTH1 --series 0 1
python run.py --dataset ETTH1 --limit 1
```

Use another Ollama address:

```
python run.py --dataset ANP_MONTHLY --host http://127.0.0.1:11435
```

Outputs go to `results/runs/carte/`:

```
results/runs/carte/ANP_MONTHLY.csv
results/runs/carte/agent_summary_ANP_MONTHLY.json
results/runs/carte/llm_artifacts/ANP_MONTHLY/dataset_0.json
```

Use `--fresh` to replace the existing output for that dataset.

Run each dataset in one call. The pooled meta-model needs at least 20 series;
using `--limit` or `--series` with fewer series disables that component for the
run.

## Fixed configuration

| Setting | Value |
|---|---|
| LLM | `gpt-oss:20b`, temperature `0.7`, reasoning `low`, seed `11` |
| Ollama context | `16384` (`run.py` sets it unless `OLLAMA_NUM_CTX` is defined) |
| Validation windows | 3, expanding |
| Scored evaluations | 12 |
| Total turns | 24 |
| Scoring | weighted relative SMAPE, weights `0.2/0.3/0.5` |
| Final decision | `seasonal_guard`, strength `0.5`, 10 cycles, gap `0.10` |
| Pool | full, 19 models |
| Prompt / catalog | v2 |
| Seed attempts | disabled |
| `best_single` | disabled |
| Pooled meta-model | enabled |
| Dataset card | enabled |

The published results average ten independent runs with seeds 11 to 20. `run.py`
uses seed 11 by default; `--seed` changes it.

## Reference results

`results/reference/summary.csv` has one row per dataset and method, plus two
aggregates: `MEAN_7` (mean of the seven dataset means) and `ALL_680` (mean over all
series). It covers 25 methods:

- 19 individual models
- mean, median, DBA, ADE and FFORMA
- CARTE

`results/reference/metrics.csv` has the per-series SMAPE and POCID for the same 25
methods. `results/reference/carte/` contains the CARTE CSV used for the reference,
the mean of the ten runs.

Rebuild the reference tables:

```
python summarize.py
```

## Tests

```
python -m pytest -q
```

The tests run without a GPU or a language model. The end-to-end test uses a
scripted client that performs twelve valid strategy evaluations, so it exercises
the full ingestion, backtest, agent loop, final decision and CSV writer.
