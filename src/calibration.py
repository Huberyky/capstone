"""Calibration helpers for demographic targets."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path


def weighted_mse(sim: list[float], emp: list[float], weights: list[float] | None = None) -> float:
    n = min(len(sim), len(emp))
    if n == 0:
        return 0.0
    w = weights[:n] if weights else [1.0] * n
    den = sum(w) or 1.0
    return sum(wi * (sim[i] - emp[i]) ** 2 for i, wi in enumerate(w)) / den


def weighted_mae(sim: list[float], emp: list[float], weights: list[float] | None = None) -> float:
    n = min(len(sim), len(emp))
    if n == 0:
        return 0.0
    w = weights[:n] if weights else [1.0] * n
    den = sum(w) or 1.0
    return sum(wi * abs(sim[i] - emp[i]) for i, wi in enumerate(w)) / den


def distribution_distance_quantiles(sim_values: list[float], emp_values: list[float]) -> float:
    if not sim_values or not emp_values:
        return 0.0
    qs = [0.1, 0.25, 0.5, 0.75, 0.9]
    sim_sorted = sorted(sim_values)
    emp_sorted = sorted(emp_values)
    def q(vals, p):
        i = int(p * (len(vals) - 1))
        return vals[i]
    return sum(abs(q(sim_sorted, p) - q(emp_sorted, p)) for p in qs) / len(qs)


def matrix_distance(sim_matrix: list[list[float]], emp_matrix: list[list[float]]) -> float:
    rows = min(len(sim_matrix), len(emp_matrix))
    if rows == 0:
        return 0.0
    total = 0.0
    count = 0
    for i in range(rows):
        cols = min(len(sim_matrix[i]), len(emp_matrix[i]))
        for j in range(cols):
            total += abs(sim_matrix[i][j] - emp_matrix[i][j])
            count += 1
    return total / max(1, count)


class DemographicCalibrator:
    """Random/grid calibration wrapper with reproducible search."""

    def __init__(self, config, output_dir: Path | str, seed: int = 42):
        self.config = config
        self.rng = random.Random(seed)
        self.output_dir = Path(output_dir) / "calibration"
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def objective_function(self, simulated_metrics: dict, empirical_targets: dict, weights: dict | None = None) -> float:
        w = weights or {f"w{i}": 1.0 for i in range(1, 9)}
        loss = 0.0
        loss += w.get("w1", 1.0) * weighted_mse(simulated_metrics.get("asfr", []), empirical_targets.get("asfr", []))
        loss += w.get("w2", 1.0) * abs(simulated_metrics.get("tfr", 0.0) - empirical_targets.get("tfr", 0.0))
        loss += w.get("w3", 1.0) * weighted_mse(simulated_metrics.get("first_marriage_rate", []), empirical_targets.get("first_marriage_rate", []))
        loss += w.get("w4", 1.0) * abs(simulated_metrics.get("mean_first_marriage_age", 0.0) - empirical_targets.get("mean_first_marriage_age", 0.0))
        loss += w.get("w5", 1.0) * abs(simulated_metrics.get("mean_first_birth_age", 0.0) - empirical_targets.get("mean_first_birth_age", 0.0))
        loss += w.get("w6", 1.0) * matrix_distance(simulated_metrics.get("education_mating_matrix", [[0.0]]), empirical_targets.get("education_mating_matrix", [[0.0]]))
        loss += w.get("w7", 1.0) * weighted_mse(simulated_metrics.get("mortality", []), empirical_targets.get("mortality", []))
        loss += w.get("w8", 1.0) * distribution_distance_quantiles(simulated_metrics.get("mechanism_distribution", []), empirical_targets.get("mechanism_distribution", []))
        return loss

    def _sample_candidate(self, parameter_space: dict[str, tuple[float, float]]) -> dict[str, float]:
        return {k: self.rng.uniform(v[0], v[1]) for k, v in parameter_space.items()}

    def _write_history(self, history: list[dict]) -> None:
        if not history:
            return
        with (self.output_dir / "calibration_loss_history.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            w.writeheader()
            w.writerows(history)

    def random_search(self, evaluate_fn, parameter_space: dict[str, tuple[float, float]], trials: int = 100) -> dict:
        best = {"loss": float("inf"), "params": {}}
        history = []
        for i in range(trials):
            candidate = self._sample_candidate(parameter_space)
            sim = evaluate_fn(candidate)
            loss = sim["loss"]
            history.append({"trial": i, "loss": loss, **candidate})
            if loss < best["loss"]:
                best = {"loss": loss, "params": candidate, "metrics": sim}
        self._write_history(history)
        (self.output_dir / "best_params.json").write_text(json.dumps(best, ensure_ascii=False, indent=2), encoding="utf-8")
        with (self.output_dir / "calibration_summary.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["best_loss"] + list(best["params"].keys()))
            w.writeheader()
            w.writerow({"best_loss": best["loss"], **best["params"]})
        return best

    def grid_search(self, evaluate_fn, grid: dict[str, list[float]]) -> dict:
        # minimal grid search implementation
        keys = list(grid.keys())
        best = {"loss": float("inf"), "params": {}}

        def rec(i, cur):
            nonlocal best
            if i == len(keys):
                sim = evaluate_fn(cur)
                if sim["loss"] < best["loss"]:
                    best = {"loss": sim["loss"], "params": dict(cur), "metrics": sim}
                return
            k = keys[i]
            for v in grid[k]:
                cur[k] = v
                rec(i + 1, cur)

        rec(0, {})
        return best

    def bayesian_like_search_placeholder(self, evaluate_fn, parameter_space: dict[str, tuple[float, float]], trials: int = 50) -> dict:
        # placeholder delegates to random search for now
        return self.random_search(evaluate_fn, parameter_space, trials=trials)
