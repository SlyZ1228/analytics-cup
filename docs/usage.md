# Using the submission

Run commands from the repository root. Python **3.13.2** was used, with NumPy
2.5.5, SciPy 1.18.1, Polars 2.2.0, Matplotlib 3.11.2, mplsoccer 1.8.1 and
Jupyter 1.1.1. The project keeps its existing `src` import layout.

## Environment

For a new checkout (installation requires internet/package availability):

```sh
python -m venv .venv
# Windows PowerShell:
.venv/Scripts/python.exe -m pip install -e ".[dev]"
# Equivalent wrapper used by the separately authored README:
# .venv/Scripts/python.exe -m pip install -r requirements.txt
# macOS/Linux equivalent after creating a Python 3.13 environment:
# .venv/bin/python -m pip install -e ".[dev]"
```

All smoke/tests below ran in the existing environment. A new virtual-environment
installation was **not** performed; no dependencies were installed during release
work. `setuptools`, declared as the build backend, was absent from the running
environment and would be obtained by pip build isolation. Clean-install success
is therefore not claimed. FFmpeg is optional and is not a Python dependency.

## Explore immediately, without source data

```sh
python -B -m src.analysis.release examples/results
python -m jupyter lab notebooks/pressing_analysis.ipynb
python -B -m examples.synthetic_demo
python -B -m unittest discover -s tests -v
```

The notebook defaults to the compact publication. Run All reproduces aggregate
charts, numerical summaries, sensitivity counts, case selection and its scalar
trajectory. Spatial case cells display approved PNG derivatives. It does not
load tracking, contact GitHub, recompute model surfaces or require FFmpeg.
Both `RECOMPUTE_CASE_SURFACES` and `EXPORT_CASE_VIDEO` default to `False`.
The player table has only primary-scheme candidates. Read once, then query:

```python
from src.analysis.release import read_release
import polars as pl
frames, players, diagnostics, episodes = read_release("examples/results")
print(players.filter((pl.col("episode_id") == "1874553:chain:59") &
                     (pl.col("player_id") == 155687)).sort("relative_time_s"))
```

The verification command below creates a temporary checkout containing only
code, compact results, PNGs and the notebook, blocks external kernel connections,
and executes all code cells from both root and notebook directory:

```sh
python -B -m scripts.check_offline_notebook
```

It requires the development Jupyter dependencies. The observed two-kernel check
took about nine seconds; the synthetic NumPy example takes about one second.

## Official one-match in-memory reproduction

```sh
python -B -m src.data.sources --match-id 1874553 --period 2 --frame 46799 --output data/reproduction/one_match
```

This **actually ran** at the pinned official revision. It fetches only inventory
and four match files; Git LFS tracking is resolved to its official media URL and
verified against the pointer's SHA-256/size. Raw bytes are never saved. Generated
Parquets and URL/revision/content provenance are written under the selected,
initially empty, ignored output directory. No imports download anything.
Tracking processing took 4.07 seconds after acquisition; network time varies
substantially. This is a full match, so allow memory for tracking, not just one
frame. A separate real local-byte run took 4.06 s and reached a measured Windows
peak working set of 1,194,397,696 bytes (about 1.11 GiB); provision at least a few
GB of free RAM. This is the observed local processing peak, not a measured online
peak or a universal bound. It loads strict snapshot `(1874553, 2, 46799)` with
22 aligned players.

Equivalent local-byte route, retaining the original directory layout:

```sh
python -B -m src.data.sources --local-raw data/raw --match-id 1874553 --period 2 --frame 46799 --output data/reproduction/local_one_match
```

Outputs must be new/empty. They deliberately do not claim full-inventory Pass 2
publication. They support `load_snapshot(..., processed_dir=Path(output)/"processed")`.
Use `GitHubMatchSource().load_match(id)` and the existing `process_metadata` /
`process_tracking` `source=` boundary or `process_match` directly in Python.
Release each match's bundle before loading another; do not refetch per snapshot.

## Full local study, explicit opt-in

Use a **separate fresh checkout/workspace**, with official raw data already in
`data/raw/matches.json` and `data/raw/<id>/<id>_<suffix>`. Never overwrite the
completed reference workstation products. The existing local workflow remains:

```sh
python -B -m src.data.pipeline --raw-dir data/raw --processed-dir data/processed
python -B -m src.data.event_pipeline --raw-dir data/raw --processed-dir data/processed --output-root data/derived/pressing
python -B -m src.analysis.pressing_pipeline --cohort pilot --resume --dry-run --output-root data/results/reproduction
python -B -m src.analysis.pressing_pipeline --cohort pilot --resume --output-root data/results/reproduction
python -B -m src.analysis.pressing_pipeline --cohort complete --resume --dry-run --output-root data/results/reproduction
python -B -m src.analysis.pressing_pipeline --cohort complete --resume --output-root data/results/reproduction
```

These full-study commands were inspected, not rerun for release. The completed
649-chain study is not rerun; measured pilot timing projected roughly 4–5 hours
for the full calculation on the original workstation. New source hashes produce
a new result namespace. Existing Pass 2 fingerprints correctly reject current
adapter edits; do not change old manifests or resume old products under new code.
Fresh preprocessing and Pass 2 publication establish new, consistent provenance.
Full remote-inventory orchestration into empirical preflight is **not integrated**;
the verified remote route is single-match only. The commands above retain the
full local-data fallback without introducing a second scientific pipeline.

For the original completed local study, the notebook can use its guarded reader
by setting `ANALYTICS_CUP_LOCAL_FULL_RUN=1` before starting Jupyter. This requires
the original `data/results/pressing/pcfrag_v1_0f115ebf8509f70d` and derived event
products. Only enable case recomputation with that full episode ledger and
processed data; compact episode context is insufficient as model input.

## Illustrations and optional video

Approved README candidates are `figures/control_robustness_tradeoff.png` and
`figures/case_fragility.png` (one pitch). Other PNGs are notebook supplements.
Do not add extra README panels beyond the organizer's supplied two-graphic rule.

`figures/pressing_case_study.mp4`, `figures/pitch_control_10hz.mp4` and
`figures/defensive_fragility.gif` are preserved locally and ignored. The notebook
prints an instruction if the optional case MP4 is absent. To regenerate the
case video, explicitly enable local case evaluation and video export. Put FFmpeg
on PATH or set `FFMPEG_BINARY`; no fixed executable path is used. The existing
notebook case export uses half-speed playback; the separately approved
pitch-control explanatory clip uses native-rate playback. Neither affects the
2 Hz empirical study. No figures or videos were regenerated during release work.
