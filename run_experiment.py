"""CLI entrypoint for ABM-BDI-LLM experiments."""

from __future__ import annotations

import argparse
import logging
import os

from dotenv import load_dotenv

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
    p.add_argument("--api-key", type=str, default=None, help="DeepSeek API key. If provided, overrides DEEPSEEK_API_KEY/.env.")
    p.add_argument("--output-dir", type=str, default="outputs")
    p.add_argument("--plot", action="store_true")

    p.add_argument("--empirical-data-dir", type=str, default="inputs/empirical")
    p.add_argument("--use-empirical-init", action="store_true")
    p.add_argument("--use-synthetic-empirical-data", action="store_true")
    p.add_argument("--calibrate", action="store_true")
    p.add_argument("--calibration-years", nargs="*", type=int, default=[2010, 2015])
    p.add_argument("--validation-years", nargs="*", type=int, default=[2020])
    p.add_argument("--calibration-method", type=str, default="random_search")
    p.add_argument("--calibration-trials", type=int, default=100)
    p.add_argument("--calibration-replications", type=int, default=3)
    p.add_argument("--target-tfr", type=float, default=None)
    p.add_argument("--target-mean-first-marriage-age", type=float, default=None)
    p.add_argument("--target-mean-first-birth-age", type=float, default=None)
    p.add_argument("--entry-age", type=int, default=18)
    p.add_argument("--use-bongaarts", action="store_true")
    p.add_argument("--use-lee-carter", action="store_true")
    p.add_argument("--use-gompertz-makeham", action="store_true")
    return p.parse_args()


def main() -> None:
    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    if args.api_key:
        os.environ["DEEPSEEK_API_KEY"] = args.api_key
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
        llm_api_key=args.api_key,
        output_dir=args.output_dir,
        empirical_data_dir=args.empirical_data_dir,
        use_empirical_init=args.use_empirical_init,
        use_synthetic_empirical_data=args.use_synthetic_empirical_data or True,
        calibrate=args.calibrate,
        calibration_years=args.calibration_years,
        validation_years=args.validation_years,
        calibration_method=args.calibration_method,
        calibration_trials=args.calibration_trials,
        calibration_replications=args.calibration_replications,
        target_tfr=args.target_tfr,
        target_mean_first_marriage_age=args.target_mean_first_marriage_age,
        target_mean_first_birth_age=args.target_mean_first_birth_age,
        entry_age=args.entry_age,
        use_bongaarts=args.use_bongaarts,
        use_lee_carter=args.use_lee_carter,
        use_gompertz_makeham=args.use_gompertz_makeham,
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
