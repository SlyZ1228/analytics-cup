"""Float64, bounded-target numerical caller. No changes to the core model.

Surfaces use native coordinates and x-fastest grid order; player rows always
match the supplied strict snapshot. Full H is never retained across chunks.
"""
from dataclasses import dataclass
import time
import numpy as np
from src.models import pitch_control as pc, fragility as fg


def research_model(**overrides) -> pc.PitchControlModel:
    values=dict(reaction_time=.7,max_speed=5.,arrival_time_sigma=.45,ball_speed=15.,attackers_control_rate=4.3,defenders_control_rate=4.3,integration_step=.01,integration_horizon=10.,gridpoint_spacing=2.5)
    return pc.PitchControlModel(**{**values,**overrides})


@dataclass
class EvaluatedSnapshot:
    snapshot: object
    defending_team_id: int
    grid: pc.SpatialGrid
    baseline: pc.PitchControlResult
    criticality: fg.DefensiveCriticalityResult
    attacking_control: np.ndarray
    local_fragility: np.ndarray
    worst_control: np.ndarray
    absorbed_control: np.ndarray
    replacement_capacity: np.ndarray
    critical_player_ids: np.ndarray  # -1 sentinel in memory, original stable IDs otherwise
    top_two_margin: np.ndarray
    diagnostics: dict


def validate_snapshot(s, defending_team_id: int) -> np.ndarray:
    """Check row alignment, Float64 finite geometry and strict 11-v-11 roles."""
    n=len(s.player_ids)
    if n!=22 or len(np.unique(s.player_ids))!=n or s.player_ids.dtype.kind not in 'iu':raise ValueError('Expected 22 unique integer identities')
    for name,shape in [('positions',(n,2)),('velocities',(n,2)),('ball_position',(2,))]:
        x=getattr(s,name)
        if x.shape!=shape or x.dtype!=np.float64 or not np.isfinite(x).all():raise ValueError('Invalid Float64 '+name)
    if s.team_ids.shape!=(n,) or s.goalkeeper_mask.shape!=(n,) or s.goalkeeper_mask.dtype!=np.bool_:raise ValueError('Unaligned role arrays')
    if isinstance(defending_team_id,(bool,np.bool_)) or defending_team_id not in (s.home_team_id,s.away_team_id) or s.home_team_id==s.away_team_id:raise ValueError('Invalid fixed defending team')
    if not np.isin(s.team_ids,[s.home_team_id,s.away_team_id]).all():raise ValueError('Unknown team')
    for team in [s.home_team_id,s.away_team_id]:
        mask=s.team_ids==team
        if mask.sum()!=11 or s.goalkeeper_mask[mask].sum()!=1:raise ValueError('Expected eleven and one keeper per team')
    return s.team_ids==defending_team_id


def evaluate_snapshot(snapshot, defending_team_id: int, *, model=None, batch_size: int=96, targets=None, verify_baseline: bool=False) -> EvaluatedSnapshot:
    """Assemble one coherent native grid; aggregate only after all slices exist.

    targets is an explicit bounded diagnostic override; production uses the entire
    actual-dimension grid. Baseline p and H always originate from the same call.
    """
    started=time.perf_counter();s=snapshot;d=validate_snapshot(s,defending_team_id);model=research_model() if model is None else model
    if isinstance(batch_size,bool) or not isinstance(batch_size,int) or batch_size<=0:raise ValueError('Invalid batch size')
    grid=pc.init_grid(s.pitch_length,s.pitch_width,model.gridpoint_spacing)
    t=grid.targets if targets is None else pc._array(targets,'targets',(None,2))
    expected=np.flatnonzero(d&~s.goalkeeper_mask);p=np.empty((22,len(t)));res=np.empty(len(t));C=np.empty((10,len(t)));removed=np.empty_like(C);rr=np.empty_like(C);PD=np.empty(len(t));baseline_seconds=0.;removal_seconds=0.
    for a in range(0,len(t),batch_size):
        b=min(a+batch_size,len(t));timer=time.perf_counter()
        result=pc.calculate_pitch_control(s.positions,s.velocities,s.ball_position,t[a:b],np.full(22,4.3,dtype=np.float64),model,store_cumulative_hazards=True)
        baseline_seconds+=time.perf_counter()-timer;timer=time.perf_counter()
        if verify_baseline:fg.validate_baseline_consistency(result.cumulative_hazards,result.individual_control)
        cr=fg.calculate_individual_criticality(result.cumulative_hazards,result.individual_control,d,s.goalkeeper_mask)
        removal_seconds+=time.perf_counter()-timer
        if not np.array_equal(cr.defender_indices,expected) or not np.array_equal(result.targets,t[a:b]):raise ValueError('Chunk row/target alignment changed')
        p[:,a:b]=result.individual_control;res[a:b]=result.residual;C[:,a:b]=cr.individual_criticality;removed[:,a:b]=cr.removed_defensive_control;rr[:,a:b]=cr.removal_residual;PD[a:b]=cr.baseline_defensive_control
        del result,cr  # Release H and time integration workspaces before the next chunk.
    baseline=pc.PitchControlResult(p,res,t,None);cr=fg.DefensiveCriticalityResult(expected,PD,C,removed,rr);attack=p[~d].sum(0)
    checks={'mass_error':float(np.max(np.abs(p.sum(0)+res-1))),'team_mass_error':float(np.max(np.abs(PD+attack+res-1))),'criticality_identity_error':float(np.max(np.abs(C-(PD-removed)))),'defense_sum_error':float(np.max(np.abs(PD-p[d].sum(0)))),'attacker_gain_identity_error':float(np.max(np.abs(C-((1-removed-rr)-attack+(rr-res)))))}
    if any(v>1e-12 for v in checks.values()):raise ValueError(f'Assembled probability invariant failed: {checks}')
    if not all(np.isfinite(x).all() for x in [p,res,C,PD,removed,rr]) or (C<-1e-12).any() or (C>p[expected]+1e-12).any() or (rr<res-1e-12).any():raise ValueError('Invalid assembled probability domain')
    F=fg.calculate_local_fragility(C);W=fg.calculate_worst_case_control(PD,F);idx=fg.identify_critical_defenders(C,expected);ids=np.full(len(t),-1,dtype=np.int64);valid=idx>=0;ids[valid]=s.player_ids[idx[valid]];sortedC=np.sort(C,axis=0);margin=sortedC[-1]-sortedC[-2]
    checks.update(baseline_residual_max=float(res.max()),removal_residual_max=float(rr.max()),numerical_horizon_warning=bool(max(res.max(),rr.max())>1e-6),baseline_seconds=baseline_seconds,removal_seconds=removal_seconds,evaluation_seconds=time.perf_counter()-started,targets=len(t),batch_size=batch_size)
    return EvaluatedSnapshot(s,defending_team_id,grid,baseline,cr,attack,F,W,fg.calculate_absorbed_control(p[expected],C),fg.calculate_replacement_capacity(p[expected],C),ids,margin,checks)


def summarize(result: EvaluatedSnapshot, onset_ball: np.ndarray) -> dict:
    """Seven full-surface weight schemes; fixed centre is episode-specific."""
    t=result.baseline.targets;current=result.snapshot.ball_position;out={}
    for name,center,bw in [('fixed_15m',onset_ball,15.),('dynamic_15m',current,15.),('uniform',None,None),('fixed_10m',onset_ball,10.),('fixed_20m',onset_ball,20.),('dynamic_10m',current,10.),('dynamic_20m',current,20.)]:
        weights=fg.uniform_weights(t) if center is None else fg.ball_proximity_weights(t,center,bw);summary=fg.aggregate_spatial_fragility(result.criticality,result.baseline.individual_control,weights)
        attack=float(fg.spatial_average(result.attacking_control,weights));res=float(fg.spatial_average(result.baseline.residual,weights));removed=fg.spatial_average(result.criticality.removed_defensive_control,weights);rr=fg.spatial_average(result.criticality.removal_residual,weights)
        if abs(attack+summary.defensive_control+res-1)>1e-12 or abs(summary.global_worst_case_control-removed.min())>1e-12:raise ValueError('Full-grid weighted identity failed')
        order=np.argsort(-summary.individual_criticality,kind='stable');second=order[1];idx=summary.critical_defender_idx
        out[name]=dict(summary=summary,weights=weights,center=center,bandwidth=bw,attacking_control=attack,weighted_residual=res,weighted_removed=removed,weighted_removal_residual=rr,critical_player_id=None if idx<0 else int(result.snapshot.player_ids[idx]),second_player_id=None if summary.max_individual_criticality<1e-6 else int(result.snapshot.player_ids[result.criticality.defender_indices[second]]),top_two_margin=float(summary.individual_criticality[order[0]]-summary.individual_criticality[second]))
    return out


def surface_arrays(result: EvaluatedSnapshot) -> dict:
    """Compact plot-ready arrays, no cumulative hazards or survival histories."""
    s=result.snapshot;c=result.criticality;g=result.grid
    return dict(targets=result.baseline.targets,grid_shape=np.array(g.shape),x_centers=g.x_centers,y_centers=g.y_centers,x_edges=g.x_edges,y_edges=g.y_edges,player_ids=s.player_ids,team_ids=s.team_ids,positions=s.positions,velocities=s.velocities,ball_position=s.ball_position,goalkeeper_mask=s.goalkeeper_mask,defender_indices=c.defender_indices,candidate_player_ids=s.player_ids[c.defender_indices],individual_control=result.baseline.individual_control,residual=result.baseline.residual,defensive_control=c.baseline_defensive_control,attacking_control=result.attacking_control,individual_criticality=c.individual_criticality,removed_defensive_control=c.removed_defensive_control,removal_residual=c.removal_residual,local_fragility=result.local_fragility,worst_control=result.worst_control,absorbed_control=result.absorbed_control,replacement_capacity=result.replacement_capacity,critical_player_ids=result.critical_player_ids,top_two_margin=result.top_two_margin)
