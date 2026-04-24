"""Scenario experiments runner."""

from __future__ import annotations

import csv
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean, stdev

from .config import ModelConfig, ScenarioConfig, default_scenarios
from .model import MarriageFertilityABM


class SimpleTable(list):
    @property
    def empty(self) -> bool:
        return len(self) == 0


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _run_replication(args: tuple) -> tuple[dict, list[dict], list[dict]]:
    """Run a single scenario replication; top-level so it is picklable for multiprocessing."""
    config: ModelConfig
    scenario: ScenarioConfig
    config, scenario, s_idx, rep = args
    model = MarriageFertilityABM(config=config, scenario=scenario, seed_offset=s_idx * 1000 + rep)
    final = model.run()
    final["scenario"] = scenario.name
    final["replication"] = rep
    snapshot: list[dict] = []
    for row in model.snapshot_agents():
        row["scenario"] = scenario.name
        row["replication"] = rep
        snapshot.append(row)
    tick_metrics: list[dict] = []
    for tm in model.tick_metrics:
        tm2 = dict(tm)
        tm2["scenario"] = scenario.name
        tm2["replication"] = rep
        tick_metrics.append(tm2)
    return final, snapshot, tick_metrics


def run_scenario_experiments(config: ModelConfig):
    """Run low/medium/high scenarios with replications in parallel and save outputs."""
    outdir = Path(config.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    scenarios = default_scenarios()
    args_list = [
        (config, scenario, s_idx, rep)
        for s_idx, scenario in enumerate(scenarios)
        for rep in range(config.replications)
    ]

    # Parallelise across all scenario×replication combinations
    n_workers = min(len(args_list), os.cpu_count() or 1)
    if n_workers > 1:
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            results = list(executor.map(_run_replication, args_list))
    else:
        results = [_run_replication(a) for a in args_list]

    long_rows: list[dict] = []
    snapshot_rows: list[dict] = []
    tick_rows: list[dict] = []
    for final, snapshot, tick_metrics in results:
        long_rows.append(final)
        snapshot_rows.extend(snapshot)
        tick_rows.extend(tick_metrics)

    grouped: dict[str, list[dict]] = {}
    for r in long_rows:
        grouped.setdefault(r["scenario"], []).append(r)
    metric_keys = [k for k in long_rows[0].keys() if k not in {"scenario", "replication"}] if long_rows else []
    summary_rows = []
    for sc, rows in grouped.items():
        rec = {"scenario": sc}
        for k in metric_keys:
            vals = [float(x[k]) for x in rows]
            rec[f"{k}_mean"] = mean(vals)
            rec[f"{k}_std"] = stdev(vals) if len(vals) > 1 else 0.0
        summary_rows.append(rec)

    _write_csv(outdir / "scenario_results_long.csv", long_rows)
    _write_csv(outdir / "scenario_results_summary.csv", summary_rows)
    _write_csv(outdir / "agent_snapshot_final.csv", snapshot_rows)
    _write_csv(outdir / "tick_metrics.csv", tick_rows)

    return SimpleTable(long_rows), SimpleTable(summary_rows), SimpleTable(snapshot_rows), SimpleTable(tick_rows)
