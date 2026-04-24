"""Plotting utilities."""

from __future__ import annotations

from pathlib import Path


def make_plots(summary_rows, output_dir: Path | str) -> None:
    """Create plots if matplotlib exists; otherwise no-op."""
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return

    out = Path(output_dir)
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    if not summary_rows:
        return

    scenarios = [r["scenario"] for r in summary_rows]

    def bar(metric: str, title: str, filename: str) -> None:
        vals = [r.get(metric, 0.0) for r in summary_rows]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(scenarios, vals)
        ax.set_title(title)
        fig.tight_layout()
        fig.savefig(fig_dir / filename)
        plt.close(fig)

    bar("first_marriage_rate_18_45_mean", "First Marriage Rate", "first_marriage_rate.png")
    bar("first_birth_rate_18_45_mean", "First Birth Rate", "first_birth_rate.png")
    bar("avg_children_adults_mean", "Avg Children", "avg_children.png")
    bar("mean_employment_stability_pressure_mean", "Employment Stability Pressure", "mechanism_emp_pressure.png")
    bar("mean_career_expectation_uncertainty_mean", "Career Expectation Uncertainty", "mechanism_career_unc.png")
    bar("mean_relationship_time_compression_mean", "Relationship Time Compression", "mechanism_time_compression.png")
    bar("mean_task_restructuring_exposure_mean", "Task Restructuring", "labor_task_restructuring.png")
    bar("share_intention_marry_partner_mean", "Intention: Marry", "bdi_marry.png")
    bar("education_homogamy_share_mean", "Education Homogamy", "education_matching.png")
