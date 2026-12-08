from __future__ import annotations
from typing import Optional, Union
from carte.config import LLMRole, ReactConfig

DATASETS = {
    "ANP_MONTHLY": "mes_11_venda_mensal.tsf",
    "NN5_WEEKLY_DATASET": "nn5_weekly_dataset.tsf",
    "M4_WEEKLY_DATASET": "m4_weekly_dataset.tsf",
    "ETTH1": "ETTH1.tsf",
    "ETTH2": "ETTH2.tsf",
    "ETTM1": "ETTM1.tsf",
    "ETTM2": "ETTM2.tsf",
}
MODELS = [
    "ARIMA",
    "ETS",
    "THETA",
    "rf",
    "catboost",
    "CWT_rf",
    "DWT_rf",
    "FT_rf",
    "CWT_catboost",
    "DWT_catboost",
    "FT_catboost",
    "ONLY_CWT_catboost",
    "ONLY_CWT_rf",
    "ONLY_DWT_catboost",
    "ONLY_DWT_rf",
    "ONLY_FT_catboost",
    "ONLY_FT_rf",
    "NaiveSeasonal",
    "NaiveMovingAverage",
]
BASELINES = ("mean", "median", "dba", "ADE", "FFORMA")
DISPLAY_NAMES = {
    "ARIMA": "ARIMA",
    "ETS": "ETS",
    "THETA": "Theta",
    "rf": "Random Forest",
    "catboost": "CatBoost",
    "CWT_rf": "Random Forest (CWT)",
    "DWT_rf": "Random Forest (DWT)",
    "FT_rf": "Random Forest (FT)",
    "CWT_catboost": "CatBoost (CWT)",
    "DWT_catboost": "CatBoost (DWT)",
    "FT_catboost": "CatBoost (FT)",
    "ONLY_CWT_catboost": "CatBoost (CWT only)",
    "ONLY_CWT_rf": "Random Forest (CWT only)",
    "ONLY_DWT_catboost": "CatBoost (DWT only)",
    "ONLY_DWT_rf": "Random Forest (DWT only)",
    "ONLY_FT_catboost": "CatBoost (FT only)",
    "ONLY_FT_rf": "Random Forest (FT only)",
    "NaiveSeasonal": "Naive Seasonal",
    "NaiveMovingAverage": "Naive Moving Average",
    "mean": "Mean",
    "median": "Median",
    "dba": "DBA",
    "ADE": "ADE",
    "FFORMA": "FFORMA",
    "CARTE": "CARTE",
}


def build_config(
    model: str = "gpt-oss:20b",
    host: str = "http://127.0.0.1:11434",
    seed: int = 11,
    reasoning: Optional[Union[bool, str]] = "low",
) -> ReactConfig:
    cfg = ReactConfig()
    cfg.name = "carte"
    cfg.pool_mode = "full"
    cfg.pool_k = 8
    cfg.n_validation_windows = 3
    cfg.backtest_mode = "expanding"
    cfg.nested_selection = True
    cfg.min_windows_for_ols = 5
    cfg.max_iterations = 12
    cfg.early_stop_patience = 4
    cfg.no_early_stop = True
    cfg.scoring_budget = True
    cfg.max_total_turns = 24
    cfg.direct_preparation = True
    cfg.score_preset = "smape_only"
    cfg.score_window_mode = "weighted"
    cfg.allow_agent_score_preset = False
    cfg.no_seed_attempts = True
    cfg.allow_best_single = False
    cfg.catalog_v2 = True
    cfg.prompt_v2 = True
    cfg.extra_actions = True
    cfg.seed_stable_pools = True
    cfg.pooled_meta_model = True
    cfg.seed_pooled_meta_model = True
    cfg.dataset_card = True
    cfg.final_strategy = "seasonal_guard"
    cfg.final_selector_max_candidates = 10
    cfg.seasonal_guard_min_strength = 0.5
    cfg.seasonal_guard_min_cycles = 10.0
    cfg.seasonal_guard_min_gap = 0.1
    cfg.combinator = LLMRole(
        model=model, temperature=0.7, base_url=host, seed=seed, reasoning=reasoning
    )
    cfg.diagnostician = LLMRole(model=None, temperature=0.2, base_url=host, seed=seed)
    cfg.reporter = LLMRole(model=None, temperature=0.2, base_url=host, seed=seed)
    cfg.final_selector = LLMRole(
        model=model, temperature=0.7, base_url=host, seed=seed, reasoning=reasoning
    )
    return cfg
