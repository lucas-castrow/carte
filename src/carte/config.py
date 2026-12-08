from __future__ import annotations
import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Literal, Optional, Union

SCORE_PRESETS: Dict[str, Dict[str, float]] = {
    "balanced": {"a_rmse": 0.3, "b_smape": 0.3, "c_mape": 0.2, "d_pocid": 0.2},
    "rmse_focus": {"a_rmse": 0.5, "b_smape": 0.2, "c_mape": 0.2, "d_pocid": 0.1},
    "direction_focus": {"a_rmse": 0.25, "b_smape": 0.25, "c_mape": 0.1, "d_pocid": 0.4},
    "robust_smape": {"a_rmse": 0.2, "b_smape": 0.5, "c_mape": 0.1, "d_pocid": 0.2},
    "scale_free_safe": {"a_rmse": 0.7, "b_smape": 0.1, "c_mape": 0.0, "d_pocid": 0.2},
    "smape_pocid_50_50": {"a_rmse": 0.0, "b_smape": 0.5, "c_mape": 0.0, "d_pocid": 0.5},
    "smape60_pocid40": {"a_rmse": 0.0, "b_smape": 0.6, "c_mape": 0.0, "d_pocid": 0.4},
    "smape40_pocid60": {"a_rmse": 0.0, "b_smape": 0.4, "c_mape": 0.0, "d_pocid": 0.6},
    "smape_only": {"a_rmse": 0.0, "b_smape": 1.0, "c_mape": 0.0, "d_pocid": 0.0},
    "pocid_only": {"a_rmse": 0.0, "b_smape": 0.0, "c_mape": 0.0, "d_pocid": 1.0},
}
FINAL_SCORE_PRESETS: tuple[str, ...] = (
    "smape_pocid_50_50",
    "smape60_pocid40",
    "smape40_pocid60",
)
SEED_TEST_PRESETS: tuple[str, ...] = FINAL_SCORE_PRESETS + ("smape_only",)
PoolMode = Literal["full", "top_k_error", "top_k_stable"]
BacktestMode = Literal["expanding", "loo"]


@dataclass
class LLMRole:
    model: Optional[str] = None
    temperature: float = 0.2
    base_url: str = "http://127.0.0.1:11434"
    seed: Optional[int] = 7
    reasoning: Optional[Union[bool, str]] = None

    @property
    def enabled(self) -> bool:
        return bool(self.model)

    def label(self) -> str:
        return self.model or "none"


@dataclass
class ReactConfig:
    name: str = "default"
    pool_mode: PoolMode = "full"
    pool_k: int = 8
    max_iterations: int = 12
    early_stop_patience: int = 4
    no_early_stop: bool = False
    scoring_budget: bool = False
    max_total_turns: int = 0
    direct_preparation: bool = False
    min_improvement: float = 0.0001
    show_attempt_history: bool = True
    score_window_mode: Literal["mean", "last", "last2", "weighted"] = "mean"
    prompt_format: str = "xml"
    catalog_v2: bool = False
    prompt_v2: bool = False
    extra_actions: bool = True
    reorder_weight_tools: bool = False
    drop_redundant_combine_actions: bool = False
    reduced_seeding: bool = False
    show_attempt_rationales: bool = True
    combinator: LLMRole = field(
        default_factory=lambda: LLMRole(model="gpt-oss:20b", temperature=0.2)
    )
    diagnostician: LLMRole = field(default_factory=LLMRole)
    reporter: LLMRole = field(default_factory=LLMRole)
    final_selector: LLMRole = field(default_factory=LLMRole)
    backtest_mode: BacktestMode = "expanding"
    nested_selection: bool = True
    final_strategy: Literal[
        "argmin",
        "ensemble",
        "prior_blend",
        "seed_gate",
        "mcs",
        "agent_family",
        "seasonal_guard",
        "seasonal_veto",
    ] = "argmin"
    final_selector_max_candidates: int = 5
    final_selector_allow_keep: bool = True
    final_selector_low_confidence_keep: bool = True
    final_selector_shuffle_seed: int = 0
    final_selector_degenerate_factor: float = 100.0
    seasonal_guard_min_strength: float = 0.5
    seasonal_guard_min_cycles: float = 10.0
    seasonal_guard_min_gap: float = 0.0
    final_prior_alpha: float = 0.0
    seed_gate_margin: float = 0.01
    final_top_m: int = 3
    final_eta: float = 5.0
    mcs_alpha: float = 0.1
    mcs_max_members: Optional[int] = None
    mcs_score_margin: float = 0.1
    seed_stable_pools: bool = True
    pooled_meta_model: bool = True
    seed_pooled_meta_model: bool = True
    dataset_card: bool = True
    drop_misaligned_models: bool = True
    pooled_meta_model_objective: Literal["per_model", "fforma"] = "fforma"
    pooled_meta_model_min_series: int = 20
    score_preset: str = "balanced"
    score_auto_candidates: Optional[List[str]] = None
    allow_agent_score_preset: bool = True
    allow_best_single: bool = True
    multi_preset_final: bool = False
    no_seed_attempts: bool = False
    n_validation_windows: int = 3
    seasonal_period: Optional[int] = None
    mape_zero: Literal["skip", "epsilon"] = "skip"
    mape_epsilon: float = 1e-08
    min_windows_for_ols: int = 5
    calibration_gate: bool = False
    calibration_gate_kendall: float = 0.85
    sanity_check_tolerance: float = 3.0

    def score_weights(self) -> Dict[str, float]:
        return dict(SCORE_PRESETS.get(self.score_preset, SCORE_PRESETS["balanced"]))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def fingerprint(self) -> str:
        d = self.to_dict()
        for flag in (
            "reorder_weight_tools",
            "drop_redundant_combine_actions",
            "reduced_seeding",
            "no_early_stop",
            "scoring_budget",
            "max_total_turns",
            "multi_preset_final",
            "no_seed_attempts",
        ):
            if not d.get(flag):
                d.pop(flag, None)
        blob = json.dumps(d, sort_keys=True, ensure_ascii=False)
        return f"{self.name}-{hashlib.sha1(blob.encode('utf-8')).hexdigest()[:10]}"

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ReactConfig":
        data = dict(data or {})
        roles = {}
        for role in ("combinator", "diagnostician", "reporter"):
            raw = data.pop(role, None)
            if isinstance(raw, dict):
                roles[role] = LLMRole(**raw)
            elif isinstance(raw, str):
                roles[role] = LLMRole(model=raw)
        known = {f for f in cls.__dataclass_fields__}
        clean = {k: v for k, v in data.items() if k in known}
        return cls(**clean, **roles)

    @classmethod
    def from_json_file(cls, path: str) -> "ReactConfig":
        with open(path, "r", encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))

    @classmethod
    def from_env(cls, base: Optional["ReactConfig"] = None) -> "ReactConfig":
        cfg = base
        if cfg is None:
            path = os.environ.get("REACT_CONFIG")
            cfg = cls.from_json_file(path) if path else cls()
        url = os.environ.get("REACT_OLLAMA_URL")
        for role, env_key in (
            ("combinator", "REACT_MODEL_COMBINATOR"),
            ("diagnostician", "REACT_MODEL_DIAGNOSTICIAN"),
            ("reporter", "REACT_MODEL_REPORTER"),
        ):
            current: LLMRole = getattr(cfg, role)
            model = os.environ.get(env_key)
            if model is not None:
                current.model = None if model.strip().lower() in {"", "none"} else model
            if url:
                current.base_url = url
        return cfg
