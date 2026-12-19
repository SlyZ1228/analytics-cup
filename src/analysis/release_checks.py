"""Frozen study checks. No raw data or network required."""
import polars as pl

def checkpoints(frames, episodes):
    """Recompute frozen paired +3 versus 0 counts; strict probability thresholds."""
    metrics = ["defensive_control", "mean_local_fragility",
               "local_worst_case_control", "global_worst_case_control"]
    keys = ["analysis_config_id", "episode_id", "weight_scheme"]
    onset = frames.filter(pl.col("relative_time_s") == 0).select(
        *keys, *[pl.col(c).alias(c + "_onset") for c in metrics])
    end = frames.filter(pl.col("relative_time_s") == 3).join(
        onset, on=keys, validate="1:1").with_columns(
            *[(pl.col(c) - pl.col(c + "_onset")).alias("delta_" + c) for c in metrics])
    end = end.join(episodes.select("analysis_config_id", "episode_id", "continuous_original_role"),
                   on=["analysis_config_id", "episode_id"], validate="m:1")
    answer = {}
    for label, scheme, continuous in [("primary", "fixed_15m", False),
                                       ("continuous", "fixed_15m", True),
                                       ("dynamic", "dynamic_15m", False)]:
        df = end.filter(pl.col("weight_scheme") == scheme)
        if continuous:
            df = df.filter(pl.col("continuous_original_role"))
        for threshold in [0.0, 0.01]:
            gain = pl.col("delta_defensive_control") > threshold
            values = df.select(pl.len().alias("episodes"), gain.sum().alias("gainers"),
                (gain & (pl.col("delta_mean_local_fragility") > threshold)).sum().alias("fragility_gain"),
                (gain & (pl.col("delta_local_worst_case_control") < -threshold)).sum().alias("local_loss"),
                (gain & (pl.col("delta_global_worst_case_control") < -threshold)).sum().alias("global_loss"))
            answer[f"{label}_{threshold:g}"] = values.row(0, named=True)
    return answer


EXPECTED = {
    "primary_0": (649, 347, 72, 35), "primary_0.01": (649, 321, 32, 10),
    "continuous_0": (318, 173, 45, 24), "continuous_0.01": (318, 159, 21, 7),
    "dynamic_0": (649, 400, 61, 28), "dynamic_0.01": (649, 376, 25, 13),
}


def check_frozen(values):
    for key, expected in EXPECTED.items():
        actual = tuple(values[key][c] for c in ["episodes", "gainers", "local_loss", "global_loss"])
        if actual != expected:
            raise ValueError(f"Frozen checkpoint mismatch: {key}: {actual} != {expected}")
    if values["primary_0"]["fragility_gain"] != 278:
        raise ValueError("Frozen fragility-gain checkpoint mismatch")


