"""Typed compact result tables, probabilities in Float64; undefined ratios are null."""
from dataclasses import asdict
import numpy as np
import polars as pl
from src.data.schemas import unique_keys
S=pl.String;I=pl.Int64;F=pl.Float64;B=pl.Boolean
KEY={'empirical_config_id':S,'analysis_config_id':S,'episode_id':S,'match_id':I,'period':I,'requested_frame':I,'defending_team_id':I,'attacking_team_id':I,'relative_time_s':F}
FRAME={**KEY,'weight_scheme':S,**{c:F for c in ['bandwidth_m','center_x','center_y','ball_x','ball_y','pitch_length','pitch_width','weight_sum','defensive_control','attacking_control','mean_local_fragility','max_individual_criticality','dependency_concentration','local_worst_case_control','global_worst_case_control','top_two_margin','weighted_baseline_residual','weighted_max_removal_residual','baseline_residual_max','removal_residual_max']},**{c:I for c in ['grid_nx','grid_ny','critical_defender_idx','critical_defender_player_id','second_player_id']},'numerical_horizon_warning':B,'dependency_defined':B,'phase_role_status':S,'tracking_role_status':S,'physical_support':B,'active_actor_count':I}
PLAYER={**KEY,'weight_scheme':S,'player_id':I,'original_row':I,'team_id':I,**{c:F for c in ['individual_control','individual_criticality','absorbed_control','replacement_capacity','removed_defensive_control','removal_residual']},**{c:B for c in ['replacement_defined','is_active_logical_presser','is_active_physical_member','is_chain_actor']}}
DIAG={**KEY,**{c:F for c in ['mass_error','team_mass_error','criticality_identity_error','defense_sum_error','attacker_gain_identity_error','baseline_residual_max','removal_residual_max','baseline_seconds','removal_seconds','evaluation_seconds','load_seconds','aggregation_seconds']},'numerical_horizon_warning':B,'targets':I,'batch_size':I,'status':S,'chain_actors_not_candidates':S}
SCHEMES={'fixed_15m','dynamic_15m','uniform','fixed_10m','fixed_20m','dynamic_10m','dynamic_20m'}

def nullable(x):return None if not np.isfinite(x) else float(x)

def metric_rows(result, summaries: dict, episode: dict, observation: dict, members: list[dict], config_id: str):
    s=result.snapshot;frame=s.frame;c=result.criticality;key={k:observation.get(k,episode.get(k)) for k in KEY};key.update(empirical_config_id=config_id,requested_frame=frame,match_id=s.match_id,period=s.period)
    frames=[];players=[];actors={r['player_id'] for r in members};logical={r['player_id'] for r in members if r['frame_start']<=frame<=r['frame_end']};physical={r['player_id'] for r in members if r['frame_physical_start']<=frame<=r['frame_end']}
    for name,v in summaries.items():
        summary=v['summary'];row={**key,**{k:val for k,val in asdict(summary).items() if k in FRAME and np.isscalar(val)},'weight_scheme':name,'bandwidth_m':v['bandwidth'],'center_x':None if v['center'] is None else float(v['center'][0]),'center_y':None if v['center'] is None else float(v['center'][1]),'ball_x':float(s.ball_position[0]),'ball_y':float(s.ball_position[1]),'pitch_length':s.pitch_length,'pitch_width':s.pitch_width,'grid_nx':result.grid.shape[1],'grid_ny':result.grid.shape[0],'weight_sum':float(v['weights'].sum()),'attacking_control':v['attacking_control'],'critical_defender_idx':None if summary.critical_defender_idx<0 else summary.critical_defender_idx,'critical_defender_player_id':v['critical_player_id'],'second_player_id':v['second_player_id'],'top_two_margin':v['top_two_margin'],'weighted_baseline_residual':v['weighted_residual'],'weighted_max_removal_residual':float(np.max(v['weighted_removal_residual'])),'dependency_defined':bool(np.isfinite(summary.dependency_concentration)),**{k:result.diagnostics[k] for k in ['baseline_residual_max','removal_residual_max','numerical_horizon_warning']},**{k:observation.get(k) for k in ['phase_role_status','tracking_role_status','physical_support','active_actor_count']}}
        row['dependency_concentration']=nullable(summary.dependency_concentration);frames.append(row)
        for i,original in enumerate(c.defender_indices):
            pid=int(s.player_ids[original]);players.append({**key,'weight_scheme':name,'player_id':pid,'original_row':int(original),'team_id':int(s.team_ids[original]),**{k:nullable(getattr(summary,k)[i]) for k in ['individual_control','individual_criticality','absorbed_control','replacement_capacity']},'removed_defensive_control':float(v['weighted_removed'][i]),'removal_residual':float(v['weighted_removal_residual'][i]),'replacement_defined':bool(np.isfinite(summary.replacement_capacity[i])),'is_active_logical_presser':pid in logical,'is_active_physical_member':pid in physical,'is_chain_actor':pid in actors})
    return frames,players,actors-set(s.player_ids[c.defender_indices].tolist())


def validate_tables(frame: pl.DataFrame, player: pl.DataFrame, diag: pl.DataFrame, episode: dict, requested: list[int], config_id: str):
    """Validate exact Cartesian scheme/candidate rows, finite metrics, IDs and keys."""
    for df,schema in [(frame,FRAME),(player,PLAYER),(diag,DIAG)]:
        if df.schema!=pl.Schema(schema):raise ValueError('Result schema mismatch')
        if df.filter((pl.col('empirical_config_id')!=config_id)|(pl.col('episode_id')!=episode['episode_id'])|(pl.col('match_id')!=episode['match_id'])|(pl.col('period')!=episode['period'])|(pl.col('defending_team_id')!=episode['defending_team_id'])).height:raise ValueError('Result provenance mismatch')
        for c,t in schema.items():
            if t==F and df.filter(pl.col(c).is_not_null()&~pl.col(c).is_finite()).height:raise ValueError('Nonfinite result '+c)
    base=['empirical_config_id','analysis_config_id','episode_id','requested_frame'];unique_keys(frame,base+['weight_scheme']);unique_keys(player,base+['weight_scheme','player_id']);unique_keys(diag,base)
    if frame.height!=len(requested)*7 or player.height!=len(requested)*70 or diag.height!=len(requested) or set(diag['requested_frame'])!=set(requested):raise ValueError('Incomplete episode results')
    if diag.filter(pl.col('status')!='success').height:raise ValueError('Failed evaluation')
    for f in requested:
        a=frame.filter(pl.col('requested_frame')==f);b=player.filter(pl.col('requested_frame')==f)
        if set(a['weight_scheme'])!=SCHEMES or b['player_id'].n_unique()!=10 or b.filter(pl.col('team_id')!=episode['defending_team_id']).height:raise ValueError('Wrong scheme/candidate coverage')
        for name in SCHEMES:
            if b.filter(pl.col('weight_scheme')==name).height!=10:raise ValueError('Missing candidates')
