from carte.settings import build_config


def test_fixed_config_matches_results():
    cfg = build_config()
    assert cfg.final_strategy == "seasonal_guard"
    assert cfg.max_iterations == 12
    assert cfg.max_total_turns == 24
    assert cfg.no_early_stop is True
    assert cfg.scoring_budget is True
    assert cfg.direct_preparation is True
    assert cfg.score_preset == "smape_only"
    assert cfg.score_window_mode == "weighted"
    assert cfg.allow_agent_score_preset is False
    assert cfg.no_seed_attempts is True
    assert cfg.allow_best_single is False
    assert cfg.seasonal_guard_min_gap == 0.10
    assert cfg.final_selector_max_candidates == 10
    assert cfg.combinator.model == "gpt-oss:20b"
    assert cfg.combinator.temperature == 0.7
    assert cfg.combinator.reasoning == "low"
