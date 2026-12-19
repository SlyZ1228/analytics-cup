"""Publish compact derived results from an intact, guarded complete study.

Run from the project root: python -B -m scripts.export_release_results
Never writes to the original study. No tracking geometry is exported.
"""
import argparse
import hashlib
import json
from pathlib import Path

import polars as pl

from src.analysis.release_checks import checkpoints, check_frozen


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def export(study, output, project_root):
    # Import the original guards before any export, without changing their manifests.
    from src.analysis.pressing_pipeline import read_results
    from src.data.event_pipeline import read_product

    study, output, project_root = Path(study), Path(output), Path(project_root)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Export destination must be empty; preserve existing publications")
    config = json.loads((study / "config.json").read_text())
    for path, expected in config["code_sha256"].items():
        if sha(project_root / path.replace("\\", "/")) != expected:
            raise ValueError("Original study implementation drift: " + path)
    f, p, d = read_results(study, "complete")
    ep = pl.concat([read_product(project_root / "data/derived/pressing", int(mid), "episodes")
                    for mid in sorted(f["match_id"].unique())]).filter(
                        pl.col("episode_id").is_in(f["episode_id"].unique().to_list()))
    if [f.height, p.height, d.height, ep.height] != [49973, 499730, 7139, 649]:
        raise ValueError("Complete study cardinality mismatch")
    counts = checkpoints(f, ep)
    check_frozen(counts)
    from src.data.schemas import unique_keys
    base = ["empirical_config_id", "analysis_config_id", "episode_id", "requested_frame"]
    unique_keys(f, base + ["weight_scheme"])
    unique_keys(p, base + ["weight_scheme", "player_id"])
    unique_keys(d, base)
    unique_keys(ep, ["analysis_config_id", "episode_id"])
    frame = f.drop("center_x", "center_y", "ball_x", "ball_y", "pitch_length", "pitch_width",
                   "weight_sum", "grid_nx", "grid_ny", "critical_defender_idx")
    context_columns = ["analysis_config_id", "episode_id", "match_id", "period", "defending_team_id",
                       "attacking_team_id", "elapsed_duration_s", "continuous_original_role",
                       "tracking_agreement_sensitivity", "all_ball_detected", "both_teams_detected50",
                       "both_teams_detected80", "all_players_detected"]
    context = ep.select(context_columns)
    diagnostic = d.drop("baseline_seconds", "removal_seconds", "evaluation_seconds", "load_seconds",
                        "aggregation_seconds", "chain_actors_not_candidates")
    player = p.filter(pl.col("weight_scheme") == "fixed_15m").drop("original_row")
    products = {"frame_metrics.parquet": (frame, base + ["weight_scheme"]),
                "episode_context.parquet": (context, ["analysis_config_id", "episode_id"]),
                "evaluation_diagnostics.parquet": (diagnostic, base),
                "player_metrics.parquet": (player, base + ["weight_scheme", "player_id"])}
    output.mkdir(parents=True, exist_ok=True)
    tables = {}
    for name, (df, keys) in products.items():
        df = df.sort(keys)
        df.write_parquet(output / name, compression="zstd", compression_level=9)
        restored = pl.read_parquet(output / name)
        if restored.schema != df.schema or not restored.equals(df):
            raise ValueError("Release roundtrip mismatch: " + name)
        tables[name] = {"rows": df.height, "schema": {c: str(t) for c, t in df.schema.items()},
                        "keys": keys, "bytes": (output / name).stat().st_size, "sha256": sha(output / name)}
    source_path = project_root / "data/release_source.json"
    source = json.loads(source_path.read_text()) if source_path.exists() else None
    manifest = {"format": "pcfrag_derived_release_v1", "purpose": "Compact derived model results; no raw tracking/events/geometry",
                "study_id": f["empirical_config_id"][0], "study_config_sha256": sha(study / "config.json"),
                "study_data_revision": None, "official_source_observed": source,
                "model": config["model"], "batch_size": config["batch_size"],
                "study_versions": config["versions"], "tables": tables, "checkpoints": counts,
                "source_products_sha256": {name: sha(study / "complete" / name) for name in
                    ["frame_metrics.parquet", "player_metrics.parquet", "evaluation_diagnostics.parquet"]},
                "player_scope": "all ten outfield candidates, primary fixed_15m only",
                "verification": "Guarded original read, recorded code hashes, unique keys, exact Float64/null-preserving sorted projections and Parquet roundtrips"}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"tables": tables, "checkpoints": counts}, indent=2))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=Path("data/results/pressing/pcfrag_v1_0f115ebf8509f70d"))
    parser.add_argument("--output", type=Path, default=Path("examples/results"))
    args = parser.parse_args()
    export(args.study, args.output, Path.cwd())


if __name__ == "__main__":
    main()
