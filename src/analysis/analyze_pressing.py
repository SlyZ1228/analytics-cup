from pathlib import Path

import polars as pl

from src.analysis.pressing_pipeline import read_results

root = Path("data/results/pressing/pcfrag_v1_0f115ebf8509f70d")

frames, players, diagnostics = read_results(root, "complete")

primary = frames.filter(pl.col("weight_scheme") == "fixed_15m")

metrics = [
    "defensive_control",
    "mean_local_fragility",
    "max_individual_criticality",
    "dependency_concentration",
    "local_worst_case_control",
    "global_worst_case_control",
]

print(primary.select(metrics).describe())

onset = primary.filter(pl.col("relative_time_s") == 0)

print(onset.select(metrics).describe())

trajectories = (
    primary.group_by("relative_time_s")
    .agg(
        pl.len().alias("n_episodes"),
        *[pl.col(m).mean().alias(m) for m in metrics],
    )
    .sort("relative_time_s")
)

print(trajectories)

baseline = onset.select(
    "episode_id",
    *[pl.col(m).alias(f"{m}_baseline") for m in metrics],
)

changes = primary.join(baseline, on="episode_id", validate="m:1").with_columns(
    *[(pl.col(m) - pl.col(f"{m}_baseline")).alias(f"delta_{m}") for m in metrics]
)

delta_trajectories = (
    changes.group_by("relative_time_s")
    .agg(*[pl.col(f"delta_{m}").mean() for m in metrics])
    .sort("relative_time_s")
)

print(delta_trajectories)

endpoint = changes.filter(pl.col("relative_time_s") == 3.0)

print(endpoint.select([f"delta_{m}" for m in metrics]).describe())


print("\nCONTROL-ROBUSTNESS TRADEOFF\n")
dp = pl.col("delta_defensive_control")
df = pl.col("delta_mean_local_fragility")
dwl = pl.col("delta_local_worst_case_control")
dwg = pl.col("delta_global_worst_case_control")

tradeoff = (
    changes.filter(pl.col("relative_time_s") > 0)
    .group_by("relative_time_s")
    .agg(
        pl.len().alias("n_episodes"),
        (dp > 0).sum().alias("control_gained"),
        ((dp > 0) & (df > 0)).sum().alias("gain_with_fragility"),
        ((dp > 0) & (dwl < 0)).sum().alias("gain_local_robustness_loss"),
        ((dp > 0) & (dwg < 0)).sum().alias("gain_global_robustness_loss"),
    )
    .with_columns(
        (pl.col("gain_with_fragility") / pl.col("control_gained")).alias(
            "pct_more_fragile"
        ),
        (pl.col("gain_local_robustness_loss") / pl.col("control_gained")).alias(
            "pct_local_robustness_loss"
        ),
        (pl.col("gain_global_robustness_loss") / pl.col("control_gained")).alias(
            "pct_global_robustness_loss"
        ),
    )
    .sort("relative_time_s")
)

print(tradeoff)

print("\nSENSITIVITY ANALYSIS:\n")
print("Are these changes practically meaningful?\n")
eps = 0.01

dp = pl.col("delta_defensive_control")
dwl = pl.col("delta_local_worst_case_control")
dwg = pl.col("delta_global_worst_case_control")

threshold_tradeoff = (
    changes.filter(pl.col("relative_time_s") > 0)
    .group_by("relative_time_s")
    .agg(
        pl.len().alias("n_episodes"),
        (dp > eps).sum().alias("control_gained"),
        ((dp > eps) & (dwl < -eps)).sum().alias("local_robustness_loss"),
        ((dp > eps) & (dwg < -eps)).sum().alias("global_robustness_loss"),
    )
    .with_columns(
        (pl.col("local_robustness_loss") / pl.col("control_gained")).alias(
            "pct_local_loss"
        ),
        (pl.col("global_robustness_loss") / pl.col("control_gained")).alias(
            "pct_global_loss"
        ),
    )
    .sort("relative_time_s")
)

print(threshold_tradeoff)

print("\nAre the results consistent over matches?")
match_tradeoff = (
    changes.filter(pl.col("relative_time_s") == 3.0)
    .group_by("match_id")
    .agg(
        pl.len().alias("n_episodes"),
        (dp > 0).sum().alias("control_gained"),
        ((dp > 0) & (dwl < 0)).sum().alias("local_robustness_loss"),
        ((dp > 0) & (dwg < 0)).sum().alias("global_robustness_loss"),
    )
    .with_columns(
        (pl.col("local_robustness_loss") / pl.col("control_gained")).alias(
            "pct_local_loss"
        ),
        (pl.col("global_robustness_loss") / pl.col("control_gained")).alias(
            "pct_global_loss"
        ),
    )
    .sort("match_id")
)

print(match_tradeoff)
