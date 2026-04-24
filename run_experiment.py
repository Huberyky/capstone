"""CLI entrypoint for ABM-BDI-LLM experiments."""

from __future__ import annotations

import argparse
import logging

try:
    from dotenv import load_dotenv
except Exception:  # noqa: BLE001
    def load_dotenv() -> None:
        return

from src.config import ModelConfig
from src.experiments import run_scenario_experiments
from src.plotting import make_plots


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group()
    g.add_argument("--use-llm", action="store_true")
    g.add_argument("--no-llm", action="store_true")
    p.add_argument("--population-size", type=int, default=500)
    p.add_argument("--years", type=int, default=30)
    p.add_argument("--ticks-per-year", type=int, default=4)
    p.add_argument("--replications", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--llm-sample-rate", type=float, default=0.05)
    p.add_argument("--llm-model", type=str, default="deepseek-chat")
    p.add_argument("--output-dir", type=str, default="outputs")
    p.add_argument("--plot", action="store_true")
    return p.parse_args()


def main() -> None:
    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    use_llm = args.use_llm and not args.no_llm
    cfg = ModelConfig(
        population_size=args.population_size,
        years=args.years,
        ticks_per_year=args.ticks_per_year,
        replications=args.replications,
        seed=args.seed,
        use_llm=use_llm,
        llm_sample_rate=args.llm_sample_rate,
        llm_model=args.llm_model,
        output_dir=args.output_dir,
    )
    long_rows, summary_rows, *_ = run_scenario_experiments(cfg)
    if args.plot:
        make_plots(summary_rows, cfg.output_dir)
    print("Done. Sample rows:")
    for row in long_rows[:5]:
        print({k: row[k] for k in ["scenario", "replication", "first_marriage_rate_18_45", "first_birth_rate_18_45", "avg_children_adults"]})
    if cfg.use_llm:
        print("LLM mode enabled. Check llm_call_count/llm_cache_hit_count/llm_fallback_count in outputs.")


if __name__ == "__main__":
    main()
