# Model and numerical API

All geometry is centred metric `(x,y)` in metres, velocities in m/s and times
in seconds. A common coordinate frame is required for players, ball and targets.
Native match geometry enters the model; home-attacks-right rotation is a display
operation only. The numerical core imports no Polars or provider/file interfaces.

`src.models.pitch_control.calculate_pitch_control(positions, velocities,
ball_position, targets, control_rates, model, store_cumulative_hazards=True)`
accepts `(N,2)`, `(N,2)`, `(2,)`, `(G,2)` and `(N,)` arrays. Output incidence
`individual_control` is `(N,G)`, residual is `(G,)` and optional cumulative hazards
are `(N,G,K)`. Row identities, Boolean team/keeper masks and rates must align.
The engine does not infer defending team or fetch data. `init_grid` returns
x-fastest target order; reshape target vectors using `grid.shape`.
See the runnable [synthetic example](../examples/synthetic_demo.py).

After reaction time, the simplified movement model projects current velocity
and assumes travel at fixed maximum speed. Logistic arrival uncertainty around
expected interception time produces arrival CDF `F_j`. For hypothetical ball
travel time `T_b` and relative time `u >= 0`, the control hazard is
`h_j(u)=lambda_j F_j(T_b+u)` and `H_j(u)=integral_0^u h_j(v) dv`.
`S(u)=exp(-sum_j H_j(u))` is uncontrolled survival and
`p_j=integral_0^U S(u)h_j(u)du` is individual cumulative incidence.
Analytical cumulative hazards and interval-mass integration are used; residual
`S(U)` is retained. Player incidence plus residual sums to one within numerical
tolerance. Incidence is not the arrival CDF. It represents first modeled control,
not calibrated pass success, threat or a deterministic spatial assignment.

`fragility.calculate_individual_criticality(H, p, defending_mask, goalkeeper_mask)`
consumes **one coherent baseline result**. It returns original player-row
`defender_indices` `(M,)`, baseline team control `(G,)`, and removal control,
residual and criticality `(M,G)`. Candidates are defending outfield players;
both keepers remain in baseline and the defending keeper remains in removals.
Candidate row `i` maps to stable player identity
`player_ids[result.defender_indices[i]]`; it is not itself a player ID.

Removing candidate `i` holds all other hazards and eligibility fixed:
`C_i(s)=P_D(s)-P_D_without_i(s)`. This is an absolute lost probability amount,
not own incidence `p_i`; `0 <= C_i <= p_i` within tolerance. Absorbed control
`B_i=p_i-C_i` measures how much of own control teammates can absorb under this
perturbation. Replacement capacity is `R_i=B_i/p_i`, undefined near zero own
control. This does not simulate tactical adaptation or identify causal effects.

`ball_proximity_weights(targets, centre, bandwidth=15)` returns nonnegative
Gaussian weights `(G,)`. `aggregate_spatial_fragility(result, p, weights)` divides
weighted sums by total weight. For normalized weighted averaging `E_w`:

| Output | Definition / interpretation |
| --- | --- |
| J_i, I_i, B_i, R_i | `E_w[p_i]`, `E_w[C_i]`, `J_i-I_i`, `(J_i-I_i)/J_i` |
| P | `E_w[P_D]`, goalkeeper included |
| F(s) | `max_i C_i(s)`, worst local removal |
| Fbar | `E_w[max_i C_i]`, removed player can vary by location |
| Fmax | `max_i E_w[C_i]`, one fixed worst removal over the region |
| W_local | `P-Fbar`, pointwise-worst remaining control averaged over space |
| W_global | `P-Fmax`, worst one fixed removal's weighted remaining control |
| Q | `Fmax/Fbar`, concentration of fragility, not a diversity score |

`Fmax <= Fbar <= P`, hence `W_local <= W_global <= P`. Aggregate replacement
is a ratio of weighted amounts, not an average of masked pointwise ratios.
Undefined in-memory ratios are NaN; persisted values are null with defined flags.
The aggregate cutoff is 1e-6; pointwise replacement cutoff is .01. Critical IDs
below the identity cutoff are undefined; exact ties select first candidate and
small winning margins should not be interpreted as confident rankings.

Study configuration: reaction .7 s; max speed 5 m/s; logistic sigma .45 s;
ball speed 15 m/s; every player rate 4.3/s; horizon 10 s; step .01 s; centred
2.5 m grid at actual pitch size, Float64, batches of 96 targets. Core defaults
remain unchanged (including .05 s); research configuration is explicit upstream.
Primary weights are fixed around onset ball with 15 m bandwidth; current ball
still determines travel time. Weights are neither hard cutoffs nor pass/threat
probabilities. Mean local fragility is interpreted alongside baseline control.

Kinematics, broadcast tracking/extrapolation, uncertain identities, finite
horizon/integration and uncalibrated control rates limit interpretation. Prior
adaptive-quadrature/convergence audits remain documented locally. Three existing
expected numerical test failures are retained (coarse default discretization in
two demanding cases and unrealistic extreme-time cancellation). Passing mass
checks alone establishes consistency, not general integration accuracy or
empirical calibration. No parameters were tuned for release.

References: [Spearman (2018)](https://static.hudl.com/craft/downloads/SSAC2018_Beyond_Expected_Goals.pdf),
[Laurie Shaw's simplified model](https://github.com/Friends-of-Tracking-Data-FoTD/LaurieOnTracking/blob/master/Metrica_PitchControl.py).
Module docstrings document exact units, validation contracts and numerical
algorithms. The defensive dependence analysis builds on this pitch-control work.
