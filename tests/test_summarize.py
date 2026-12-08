from pathlib import Path

from summarize import build_metrics, build_summary

ROOT = Path(__file__).resolve().parents[1]


def test_reference_metrics_cover_all_methods():
    metrics = build_metrics(ROOT / "data", ROOT / "results" / "reference")
    summary = build_summary(metrics)

    assert len(metrics) == 680 * 25
    assert metrics["method"].nunique() == 25
    assert set(summary["dataset"]) == {
        "ANP_MONTHLY",
        "NN5_WEEKLY_DATASET",
        "M4_WEEKLY_DATASET",
        "ETTH1",
        "ETTH2",
        "ETTM1",
        "ETTM2",
        "MEAN_7",
        "ALL_680",
    }


def test_carte_aggregate_matches_reported_value():
    metrics = build_metrics(ROOT / "data", ROOT / "results" / "reference")
    summary = build_summary(metrics)
    carte = summary[
        (summary["dataset"] == "ALL_680") & (summary["method"] == "CARTE")
    ].iloc[0]
    assert abs(float(carte["smape_mean"]) - 13.7769) < 0.01
