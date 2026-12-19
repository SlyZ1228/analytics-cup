"""Offline reader for a compact derivative publication, never a model checkpoint.

``frames, players, diagnostics, episodes = read_release(Path('examples/results'))``
validates once; reuse those dataframes for plotting. No raw files, network or
original-machine paths are needed. File hashes detect accidental corruption;
they are integrity checks, not a digital signature authenticating the manifest.
"""
import hashlib
import json
from pathlib import Path

import polars as pl

from src.analysis.release_checks import checkpoints, check_frozen

S, I, F, B = pl.String, pl.Int64, pl.Float64, pl.Boolean
KEY = {"empirical_config_id": S, "analysis_config_id": S, "episode_id": S,
       "match_id": I, "period": I, "requested_frame": I, "defending_team_id": I,
       "attacking_team_id": I, "relative_time_s": F}
BASE = ["empirical_config_id", "analysis_config_id", "episode_id", "requested_frame"]
FRAME = {**KEY, "weight_scheme": S, **{c: F for c in ["bandwidth_m", "defensive_control", "attacking_control",
    "mean_local_fragility", "max_individual_criticality", "dependency_concentration", "local_worst_case_control",
    "global_worst_case_control", "top_two_margin", "weighted_baseline_residual", "weighted_max_removal_residual",
    "baseline_residual_max", "removal_residual_max"]}, **{c: I for c in ["critical_defender_player_id", "second_player_id"]},
    "numerical_horizon_warning": B, "dependency_defined": B, "phase_role_status": S,
    "tracking_role_status": S, "physical_support": B, "active_actor_count": I}
PLAYER = {**KEY, "weight_scheme": S, "player_id": I, "team_id": I, **{c: F for c in ["individual_control",
    "individual_criticality", "absorbed_control", "replacement_capacity", "removed_defensive_control", "removal_residual"]},
    **{c: B for c in ["replacement_defined", "is_active_logical_presser", "is_active_physical_member", "is_chain_actor"]}}
DIAG = {**KEY, **{c: F for c in ["mass_error", "team_mass_error", "criticality_identity_error", "defense_sum_error",
    "attacker_gain_identity_error", "baseline_residual_max", "removal_residual_max"]}, "numerical_horizon_warning": B,
    "targets": I, "batch_size": I, "status": S}
CONTEXT = {"analysis_config_id": S, "episode_id": S, "match_id": I, "period": I,
    "defending_team_id": I, "attacking_team_id": I, "elapsed_duration_s": F, **{c: B for c in ["continuous_original_role",
    "tracking_agreement_sensitivity", "all_ball_detected", "both_teams_detected50", "both_teams_detected80", "all_players_detected"]}}
SCHEMAS = {"frame_metrics.parquet": FRAME, "player_metrics.parquet": PLAYER,
           "evaluation_diagnostics.parquet": DIAG, "episode_context.parquet": CONTEXT}
SCHEMES = {"fixed_15m", "dynamic_15m", "uniform", "fixed_10m", "fixed_20m", "dynamic_10m", "dynamic_20m"}


def _unique(df, keys):
    if any(df[c].null_count() for c in keys) or df.select(keys).is_duplicated().any():
        raise ValueError("Null or duplicate release key: " + ",".join(keys))


def validate_tables(frames, players, diagnostics, episodes):
    """Check schemas, finite values, Cartesian coverage, identities and join clocks."""
    tables = [frames, players, diagnostics, episodes]
    for df, schema in zip(tables, [FRAME, PLAYER, DIAG, CONTEXT]):
        if dict(df.schema) != schema or not df.height:
            raise ValueError("Unexpected release table schema or empty table")
        for name, dtype in schema.items():
            if dtype == F and df.filter(pl.col(name).is_not_null() & ~pl.col(name).is_finite()).height:
                raise ValueError("Nonfinite release value: " + name)
    _unique(frames, BASE + ["weight_scheme"])
    _unique(players, BASE + ["weight_scheme", "player_id"])
    _unique(diagnostics, BASE)
    _unique(episodes, ["analysis_config_id", "episode_id"])
    if episodes["episode_id"].n_unique() != episodes.height:
        raise ValueError("Mixed episode configurations")
    identity = ["analysis_config_id", "episode_id", "match_id", "period", "defending_team_id", "attacking_team_id"]
    for df in tables[:3]:
        if any(df[c].null_count() for c in KEY):
            raise ValueError("Missing observation identity")
        if df.select(identity).unique().join(episodes.select(identity), on=identity, how="anti").height:
            raise ValueError("Episode context identity mismatch")
    if frames["empirical_config_id"].n_unique() != 1:
        raise ValueError("Mixed study configurations")
    times = [i / 2 for i in range(-4, 7)]
    n = episodes.height
    if frames.height != n * 77 or diagnostics.height != n * 11 or players.height != n * 110:
        raise ValueError("Incomplete release coverage")
    if set(frames["weight_scheme"]) != SCHEMES or set(players["weight_scheme"]) != {"fixed_15m"}:
        raise ValueError("Wrong weight scheme coverage")
    coverage = frames.group_by("episode_id", "weight_scheme").agg(
        pl.len().alias("n"), pl.col("relative_time_s").sort().alias("times"))
    if coverage.height != n * 7 or coverage.filter(pl.col("n") != 11).height or any(v != times for v in coverage["times"].to_list()):
        raise ValueError("Incomplete relative time window")
    onset = frames.filter((pl.col("relative_time_s") == 0) & (pl.col("weight_scheme") == "fixed_15m")).select(
        "episode_id", pl.col("requested_frame").alias("onset_frame"))
    clock = frames.join(onset, on="episode_id", validate="m:1")
    if clock.filter((pl.col("requested_frame") - pl.col("onset_frame")) != 10 * pl.col("relative_time_s")).height:
        raise ValueError("Native frame / relative time mismatch")
    observation = list(KEY)
    expected = frames.select(observation).unique()
    if expected.height != n * 11 or diagnostics.select(observation).join(expected, on=observation, how="anti").height:
        raise ValueError("Diagnostic join mismatch")
    if diagnostics.filter(pl.col("status") != "success").height or diagnostics["status"].null_count():
        raise ValueError("Failed diagnostic observation")
    if players.select(observation).unique().join(expected, on=observation, how="anti").height:
        raise ValueError("Player join mismatch")
    candidates = players.group_by(BASE).agg(pl.len().alias("n"), pl.col("player_id").n_unique().alias("ids"))
    if candidates.height != n * 11 or candidates.filter((pl.col("n") != 10) | (pl.col("ids") != 10)).height:
        raise ValueError("Missing removal candidates")
    if players.filter(pl.col("team_id") != pl.col("defending_team_id")).height:
        raise ValueError("Wrong candidate team")
    for name, flag, df in [("dependency_concentration", "dependency_defined", frames),
                           ("replacement_capacity", "replacement_defined", players)]:
        if df[flag].null_count() or df.filter(pl.col(name).is_not_null() != pl.col(flag)).height:
            raise ValueError("Undefined ratio flag mismatch")
    required_floats = [c for c, t in FRAME.items() if t == F and c not in {"bandwidth_m", "dependency_concentration"}]
    if any(frames[c].null_count() for c in required_floats):
        raise ValueError("Missing frame metric")
    if any(diagnostics[c].null_count() for c, t in DIAG.items() if t == F):
        raise ValueError("Missing numerical diagnostic")
    required_player = [c for c, t in PLAYER.items() if t == F and c != "replacement_capacity"]
    if any(players[c].null_count() for c in required_player):
        raise ValueError("Missing player metric")
    if episodes["continuous_original_role"].null_count() or episodes["elapsed_duration_s"].null_count():
        raise ValueError("Missing sensitivity context")
    errors = ["mass_error", "team_mass_error", "criticality_identity_error", "defense_sum_error", "attacker_gain_identity_error"]
    if diagnostics.filter(pl.any_horizontal([pl.col(c).abs() > 1e-12 for c in errors])).height:
        raise ValueError("Numerical invariant exceeds the study tolerance")
    for output, loss in [("local_worst_case_control", "mean_local_fragility"),
                         ("global_worst_case_control", "max_individual_criticality")]:
        if frames.filter((pl.col(output) - (pl.col("defensive_control") - pl.col(loss))).abs() > 1e-12).height:
            raise ValueError("Worst-case identity mismatch")


def read_release(root):
    """Return (frames, primary players, diagnostics, derived episode context).

    ``root`` contains manifest.json and four compact Parquets. This publication
    is study-specific: all frozen acceptance counts are recomputed on loading.
    Missing/corrupt products and altered schemas fail before notebook analysis.
    """
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("format") != "pcfrag_derived_release_v1" or set(manifest.get("tables", {})) != set(SCHEMAS):
        raise ValueError("Unsupported or incomplete derived release manifest")
    tables = {}
    for name, schema in SCHEMAS.items():
        path = root / name  # Fixed allowlist prevents manifest-controlled path traversal.
        entry = manifest["tables"][name]
        if not path.is_file():
            raise FileNotFoundError(f"Missing derived release product: {path}")
        if path.stat().st_size != entry["bytes"] or hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError("Corrupt release product: " + name)
        df = pl.read_parquet(path)
        if df.height != entry["rows"] or {c: str(t) for c, t in df.schema.items()} != entry["schema"] or dict(df.schema) != schema:
            raise ValueError("Release manifest/schema mismatch: " + name)
        tables[name] = df
    values = tuple(tables[n] for n in ["frame_metrics.parquet", "player_metrics.parquet",
                                        "evaluation_diagnostics.parquet", "episode_context.parquet"])
    validate_tables(*values)
    if values[0]["empirical_config_id"].unique().to_list() != [manifest["study_id"]]:
        raise ValueError("Study identity mismatch")
    actual = checkpoints(values[0], values[3])
    check_frozen(actual)
    if actual != manifest["checkpoints"]:
        raise ValueError("Release checkpoint summary mismatch")
    return values


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path("examples/results"))
    args = parser.parse_args()
    f, p, d, e = read_release(args.root)
    print(json.dumps({"frames": f.height, "primary_players": p.height,
                      "diagnostics": d.height, "episodes": e.height,
                      "checkpoints": checkpoints(f, e)}, indent=2))
