# Compact derived results

These four Parquet files contain model summaries, not SkillCorner raw data.
They contain no player/ball coordinates, velocities, tracking arrays, event or
phase tables, roster names, or case-surface NPZs. Stable provider IDs remain as
join keys. Rendered figures elsewhere are selected analytical illustrations.

The complete study contains 649 chains from ten matches, eleven observations
per chain and seven spatial weighting schemes. `frame_metrics.parquet` contains
49,973 rows; `episode_context.parquet` 649; `evaluation_diagnostics.parquet`
7,139. `player_metrics.parquet` contains all 71,390 candidate rows for the
primary fixed-15-m scheme only. It cannot answer individual-player queries for
other weighting schemes. Null replacement/dependency ratios mean undefined,
not zero. All model amounts remain Float64 without rounding.

`manifest.json` documents exact schemas, keys, byte counts, SHA-256 hashes,
original study/config/product fingerprints, numerical parameters and software
versions. The original study's upstream Git commit was not recorded, so
`study_data_revision` is null. The separately verified official revision is an
observed source, not a retroactively claimed study revision. A real one-match
byte/logical comparison is described in [data reproducibility](../../docs/data_reproducibility.md).

Load and validate once with `src.analysis.release.read_release`. This derivative
publication cannot be used as an empirical pipeline checkpoint or resumed run.
Its original guarded export verified complete-run hashes, recorded code hashes,
keys, all frozen result counts and exact sorted projections, including nulls.
SHA-256 checks provide integrity, not authentication of an untrusted manifest.

Rebuilding requires the original full results and original audited source,
plus guarded episode products. A fresh study requires official source data and
the full processing/model pipeline. See [usage](../../docs/usage.md).
