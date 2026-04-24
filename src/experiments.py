"""Scenario experiments runner."""

from __future__ import annotations

import csv
from pathlib import Path
from statistics import mean, stdev

from .config import ModelConfig, default_scenarios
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


def run_scenario_experiments(config: ModelConfig):
    """Run low/medium/high scenarios with replications and save outputs."""
    outdir = Path(config.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    long_rows: list[dict] = []
    snapshot_rows: list[dict] = []
    tick_rows: list[dict] = []

    for s_idx, scenario in enumerate(default_scenarios()):
        for rep in range(config.replications):
            model = MarriageFertilityABM(config=config, scenario=scenario, seed_offset=s_idx * 1000 + rep)
            final = model.run()
            final["scenario"] = scenario.name
            final["replication"] = rep
            long_rows.append(final)
            for row in model.snapshot_agents():
                row["scenario"] = scenario.name
                row["replication"] = rep
                snapshot_rows.append(row)
            for tm in model.tick_metrics:
                tm2 = dict(tm)
                tm2["scenario"] = scenario.name
                tm2["replication"] = rep
                tick_rows.append(tm2)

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
