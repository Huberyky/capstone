from src.config import ModelConfig
from src.experiments import run_scenario_experiments


def test_scenarios_run(tmp_path):
    cfg = ModelConfig(population_size=60, years=2, replications=1, output_dir=tmp_path, use_llm=False)
    long_df, summary_df, snapshot_df, tick_df = run_scenario_experiments(cfg)
    assert len(long_df) == 3
    assert not summary_df.empty
    assert not snapshot_df.empty
    assert not tick_df.empty
