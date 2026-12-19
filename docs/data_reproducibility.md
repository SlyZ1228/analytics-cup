# Data, provenance and reproduction boundaries

The official [PySport dataset link](https://github.com/PySport/analytics_cup_analyst)
points to [SkillCorner/opendata/data](https://github.com/SkillCorner/opendata/tree/master/data).
Its actual inventory and `data/matches/<id>/<id>_*` layout were checked online.
The release adapter pins commit
`4340d274572876239c154c90bc507a9b3250a656`, resolved from the official repository
on December 18, 2026. It has 20 inventory IDs, despite older README prose saying
ten. A generic repository name was not substituted for the linked release.

The study's own original upstream Git revision was not recorded. The pinned
revision above is a separately verified source for fresh reproduction, not a
fabricated historical provenance claim. Inventory bytes differ from the local
copy; the ID inventory and individual-match byte comparisons are reported in the
local release handoff. The adapter records actual consumed URLs, revision,
lengths and SHA-256. Git LFS content is checked against its pointer's hash/size.
The 20 inventory IDs match the local study. Inventory and both match CSVs differ
only by local CRLF versus hosted LF bytes. For match 1874553, metadata/tracking
bytes match exactly; all metadata, participation, frame and tracking tables match
exactly. Event/phase tables match except for their correctly different source
hash column. Strict snapshot `(1874553,2,46799)` and a nine-target baseline and
criticality comparison match exactly. This is one verified match, not proof of
byte parity or full-study replication across all 20 matches.
No raw downloads, repository clone or full-provider archive is bundled.

Local layout remains `data/raw/matches.json`, then `data/raw/<id>/` with
`<id>_match.json`, `<id>_tracking_extrapolated.jsonl`, `<id>_dynamic_events.csv`,
and `<id>_phases_of_play.csv`. Generated metadata/rosters/participation are global
Parquets; tracking/frames/events/phases are partitioned by match. Original
publication guards and source hashes remain authoritative. The new one-match
route publishes to a separate initially empty output, with truthful
`single_match_reproduction_not_full_inventory` scope, not a fake full Pass 2
manifest. It does not enter empirical preflight as if all matches were processed.

The [usage guide](usage.md) gives exact one-match remote/local commands and the
existing full local-data sequence. Full remote-inventory orchestration is not
connected to the original empirical preflight; this is an explicit deadline
limitation. No complete study or cohort expansion was run for release. Existing
completed files/checkpoint manifests are immutable reference inputs. Changes at
byte-read boundaries and new source modules intentionally change future source
fingerprints. Old Pass 2 code hashes must reject such drift; do not alter their
success records to force reuse. Fresh complete preprocessing establishes a new
namespace for a fresh study.

Original 10 Hz tracking, raw frame IDs/clock, native centred metres, actual pitch
dimensions, participation bounds and trailing OLS velocity rules are retained.
Detected, extrapolated and unknown observations remain distinct. Strict
`valid_snapshot` requires complete eligible 11-v-11 geometry and finite velocity;
it is not evidence of live play or observed possession. Missing possession/phase
is not dead ball. Ten of the 20 matches meet the independently established
participation/geometry requirements. Source selection and extrapolation limit
generalization; all-player direct detection is not required.

The study contains 649 complete chains, sampled at 2 Hz from logical onset minus
2 s to plus 3 s, eleven observations per episode. Logical onset may lag physical
engagement; the window need not contain the whole chain. Original pressing team
is fixed throughout. Provider phase and tracking possession can disagree; native
continuous original-role sensitivity contains 318 chains, not a reconstructed
turnover label. Outcomes and future annotations are retrospective. Overlapping
episodes within matches are not independent. Results and the selected case are
descriptive, not causal movement-attribution or calibrated predictive evidence.

The small [derived publication](../examples/results/DATASET.md) is intended for
immediate offline analysis. It stores Float64 summaries and stable join IDs,
not coordinates, velocities, provider tables or roster dumps. The manifest
documents exact schemas, keys, original study/config/product hashes, numerical
configuration, source caveats and file hashes. Its public reader validates
integrity, joins, eleven-time/seven-scheme/ten-candidate coverage and frozen
counts. It is distinct from a resumable full-run checkpoint. The pre-edit export
was checked as exact sorted projections with preserved nulls and no rounding.

`python -B -m scripts.export_release_results --study <original-root> --output <empty-folder>`
rebuilds the compact publication **only with the original audited implementation**
and guarded full outputs/episode products available. It deliberately rejects
recorded implementation drift after the new source adapter was added. Use an
original validated source snapshot rather than weakening checks. The included
publication was created before those edits; its file hashes do not depend on
having the original machine or source dataset available to read it offline.

Copyright/license: [MIT](../LICENSE.md) covers Zayan Niaz's original project code,
subject to owner review before publication. It does not relicense SkillCorner
data, third-party assets or dependencies. Consult the
[official provider license](https://github.com/SkillCorner/opendata/blob/master/LICENSE)
and competition terms for those materials. SkillCorner and PySport supplied the
source data and ecosystem; Spearman and Shaw supplied pitch-control foundations.
Only compact derived summaries and necessary rendered illustrations are intended
for this repository. Raw data, processed geometry, complete checkpoints, NPZs,
working notes and editing videos remain local and ignored.
