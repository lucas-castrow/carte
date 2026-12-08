from __future__ import annotations
import os
import shutil
import time
from typing import Any, Dict, Optional, Sequence
from carte import pipeline
from carte.config import ReactConfig
from carte.csv_writer import ResultWriter, compute_metrics, write_dataset_summary
from carte.ingest import count_series
from carte.llm import build_client, check_client
from carte.settings import DATASETS, MODELS


def run_dataset(
    dataset: str,
    config: ReactConfig,
    data_dir: str,
    output_dir: str,
    experiment: str = "carte",
    indices: Optional[Sequence[int]] = None,
    limit: Optional[int] = None,
    fresh: bool = False,
    save_artifacts: bool = True,
    client: Any = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset: {dataset}")
    source_file = DATASETS[dataset]
    results_dir = os.path.join(data_dir, "forecasts")
    source_dir = os.path.join(data_dir, "series")
    if client is None:
        ok, detail = check_client(build_client(config.combinator))
        if not ok:
            raise RuntimeError(
                f"LLM unavailable at {config.combinator.base_url}: {detail}. Start Ollama and pull the model before running CARTE."
            )
    todo = list(indices) if indices is not None else None
    if todo is None and limit is not None:
        total = count_series(dataset, MODELS[0], results_dir)
        todo = list(range(min(int(limit), total)))
    if fresh:
        csv_path = os.path.join(output_dir, experiment, f"{dataset}.csv")
        artifacts = os.path.join(output_dir, experiment, "llm_artifacts", dataset)
        if os.path.exists(csv_path):
            os.remove(csv_path)
        if os.path.isdir(artifacts):
            shutil.rmtree(artifacts)
    writer = ResultWriter(
        dataset=dataset,
        experiment=experiment,
        results_dir=output_dir,
        save_artifacts=save_artifacts,
    )
    started = time.perf_counter()
    outcomes = []
    ok_count = 0
    failed = []
    if verbose:
        print(f"dataset : {dataset}")
        print(f"source  : {source_file}")
        print(f"output  : {writer.csv_path}")
        print(f"series  : {('all' if todo is None else todo)}")
    for outcome in pipeline.run_dataset(
        models=list(MODELS),
        dataset=dataset,
        source_file=source_file,
        config=config,
        source_dir=source_dir,
        results_dir=results_dir,
        indices=todo,
        client=client,
    ):
        outcomes.append(outcome)
        writer.write(outcome, regressor=experiment)
        if outcome.success:
            ok_count += 1
            metrics = compute_metrics(outcome.forecast, outcome.test_values)
            if verbose:
                attempt = outcome.react.final_attempt
                print(
                    f"[{outcome.dataset_index:>4}] {attempt.spec['combine']:<14} score={attempt.score:7.4f} smape={metrics['smape'] * 100:6.2f} pocid={metrics['pocid']:6.2f}"
                )
        else:
            failed.append(f"{outcome.dataset_index}: {outcome.error}")
            if verbose:
                print(f"[{outcome.dataset_index:>4}] failed: {outcome.error}")
    if save_artifacts:
        write_dataset_summary(
            outcomes,
            os.path.join(writer.base_dir, f"agent_summary_{dataset}.json"),
        )
    elapsed = time.perf_counter() - started
    if verbose:
        print(f"done in {elapsed:.1f}s | ok={ok_count} failed={len(failed)}")
        print(f"csv: {writer.csv_path}")
    return {
        "dataset": dataset,
        "experiment": experiment,
        "csv_path": writer.csv_path,
        "n_ok": ok_count,
        "n_failed": len(failed),
        "failures": failed,
        "elapsed_s": elapsed,
        "outcomes": outcomes,
    }
