"""Provider-chain ledgers and exact fixed-team sampling, with independent role evidence."""
import numpy as np
import polars as pl
from src.data.phases import lookup_phases
from src.data.schemas import FRAMES, unique_keys
CONFIG_ID='pressing_chain_logical_v1'
SEED=20261216
OFFSETS=tuple(range(-20,31,5))
I=pl.Int64;B=pl.Boolean;D=pl.Float64;S=pl.String
EPISODES={**{c:S for c in ['analysis_config_id','episode_id','provider_outcome','identity_reason','primary_exclusion_reason','onset_phase_type','onset_phase_status','onset_tracking_status']},**{c:I for c in ['match_id','period','pressing_chain_index','frame_start','frame_physical_start','frame_end','defending_team_id','attacking_team_id','member_count','actor_count','carrier_count','linked_possession_count','declared_length','onset_phase_index','onset_phase_team_id','onset_tracking_team_id','available_count','first_phase_change_frame','first_phase_gap_frame','first_phase_boundary_frame','first_tracking_disagreement_frame','first_post_context_unconfirmed_frame','selection_rank']},**{c:D for c in ['elapsed_duration_s','physical_span_s','physical_lead_s','annotated_union_s','unannotated_gap_s','coverage_fraction']},**{c:B for c in ['identity_valid','exact_onset','strict_onset','phase_onset_agrees','onset_boundary','eligible_onset','source_phase_reference_fault','onset_before_linked_reception','complete_window','coverage80','continuous_original_role','chain_continuous_original_role','tracking_agreement_sensitivity','all_ball_detected','both_teams_detected50','both_teams_detected80','all_players_detected','pilot_selected','main_selected']}}
MEMBERS={**{c:S for c in ['analysis_config_id','episode_id','event_id','event_subtype','associated_player_possession_event_id','end_type']},**{c:I for c in ['match_id','period','pressing_chain_index','index_in_pressing_chain','player_id','team_id','player_in_possession_id','frame_start','frame_physical_start','frame_end','linked_pp_start','linked_pp_end']}}
SCHEDULE={**{c:t for c,t in FRAMES.items() if c not in ['period','in_play']},'period':I,**{c:S for c in ['analysis_config_id','episode_id','missing_reason','phase_role_status','tracking_role_status']},**{c:I for c in ['requested_frame','defending_team_id','attacking_team_id','tracking_player_team_id','tracking_group_team_id','active_member_count','active_actor_count']},**{c:D for c in ['relative_time_s','physical_relative_time_s','physical_lead_s','defending_detection_fraction','attacking_detection_fraction']},**{c:B for c in ['present','geometry_available','within_chain_span','logical_gap_inside_span','physical_support','before_physical_onset','is_chain_terminal_or_after','post_context_confirmed']}}
from src.data.phases import CONTEXT
SCHEDULE.update(CONTEXT)


def typed(rows: list[dict], schema: dict) -> pl.DataFrame:
    return pl.DataFrame(rows,schema=schema,strict=True) if rows else pl.DataFrame(schema=schema)


def union_seconds(rows: list[dict], fps: float) -> float:
    """Continuous elapsed union; point intervals contribute zero, not one/fps."""
    intervals=sorted((r['frame_start'],r['frame_end']) for r in rows);total=0;a,b=intervals[0]
    for c,d in intervals[1:]:
        if c>b:total+=b-a;a,b=c,d
        else:b=max(b,d)
    return (total+b-a)/fps


def chain_reason(rows: list[dict]) -> str | None:
    """One PP per step; several distinct actors at one step are legitimate."""
    for key in ['period','team_id','linked_opposition_team_id','pressing_chain_length','pressing_chain_end_type']:
        if len({r[key] for r in rows})!=1:return 'inconsistent_'+key
    length=rows[0]['pressing_chain_length']
    if not isinstance(length,int) or length<2:return 'invalid_declared_length'
    if not all(r['identity_valid'] for r in rows):return 'invalid_identity_or_link'
    if any(r.get(key) is not True for r in rows for key in ['logical_start_anchor_exact','end_anchor_exact','physical_start_anchor_exact']):return 'invalid_member_anchor'
    if len({r['event_id'] for r in rows})!=len(rows):return 'duplicate_member'
    steps={r['index_in_pressing_chain'] for r in rows}
    if steps!=set(range(1,length+1)):return 'invalid_steps'
    if len({r['associated_player_possession_event_id'] for r in rows})!=length:return 'invalid_possession_count'
    if any(len({r['associated_player_possession_event_id'] for r in rows if r['index_in_pressing_chain']==step})!=1 for step in steps):return 'invalid_step_mapping'
    return None


def role_status(team, opposition, boundary=False) -> str:
    if boundary:return 'ambiguous_boundary'
    return 'unknown' if team is None else 'agrees' if team==opposition else 'opposite'


def frame_context(frames: pl.DataFrame, phases: pl.DataFrame, roster: pl.DataFrame, match: dict) -> pl.DataFrame:
    """Reusable in-memory context; original frame data is never overwritten."""
    keys=frames.select('match_id','period','frame');ctx=lookup_phases(keys,phases).drop('match_id','period','frame')
    people=dict(roster.select('player_id','team_id').iter_rows());groups={'home team':match['home_team_id'],'away team':match['away_team_id']}
    return frames.hstack(ctx).with_columns(pl.col('possession_player_id').replace_strict(people,default=None,return_dtype=I).alias('tracking_player_team_id'),pl.col('possession_group').replace_strict(groups,default=None,return_dtype=I).alias('tracking_group_team_id'))


def case_schedule_frames(start: int,end: int) -> list[int]:
    """Duration-case helper only, 2 Hz and explicit onset/end/final anchors."""
    if end<start:raise ValueError('Reversed interval')
    return sorted(set(range(start-10,end+11,5))|{start,end,end+10})


def build_chains(events: pl.DataFrame, frames: pl.DataFrame, phases: pl.DataFrame, roster: pl.DataFrame, match: dict):
    """Return every chain, member bridge and eleven rows per eligible onset.

    Tied earliest members: onset-before-reception is true if any tied member
    precedes its linked possession. Geometry is not censored by phase/tracking changes. Native-frame continuity
    supplies a separate conservative sensitivity and post-onset context mask.
    """
    if match['fps']!=10:raise ValueError('Primary schedule requires native 10 Hz')
    ctx=frame_context(frames,phases,roster,match);cmap={(r['period'],r['frame']):r for r in ctx.iter_rows(named=True)};bounds={p:(g['frame'].min(),g['frame'].max()) for (p,),g in frames.filter(pl.col('period').is_in([1,2])).group_by('period')}
    episodes=[];members=[];schedule=[]
    selected=events.filter((pl.col('event_type_id')==9)&(pl.col('pressing_chain')==True))
    for (chain,),g in selected.group_by('pressing_chain_index',maintain_order=True):
        rows=g.sort('frame_start','event_id').to_dicts();r=rows[0];start=min(x['frame_start'] for x in rows);end=max(x['frame_end'] for x in rows);physical=min(x['frame_physical_start'] if x['frame_physical_start'] is not None else x['frame_start'] for x in rows);period=r['period'];mid=match['match_id'];defense=r['team_id'];attack=r['linked_opposition_team_id'];eid=f'{mid}:chain:{chain}'
        reason=chain_reason(rows) if chain is not None else 'missing_chain_id';on=cmap.get((period,start));ps=role_status(on['phase_team_id'],attack,on['phase_boundary_ambiguous']) if on else 'unknown';ts=role_status(on['possession_team_id'],attack) if on else 'unknown'
        exact=on is not None;strict=bool(on and on['valid_snapshot']);phaseagree=bool(on and on['phase_team_id']==attack and attack is not None);boundary=bool(on and on['phase_boundary_ambiguous'])
        if on and on['tracking_player_team_id'] is not None and on['tracking_group_team_id'] is not None and on['tracking_player_team_id']!=on['tracking_group_team_id']:ts='source_conflict'
        exclusion=reason or ('missing_onset' if not exact else 'invalid_snapshot' if not strict else 'phase_role_unknown_or_opposite' if not phaseagree else 'shared_phase_boundary' if boundary else None)
        e={c:None for c in EPISODES};e.update(analysis_config_id=CONFIG_ID,episode_id=eid,match_id=mid,period=period,pressing_chain_index=chain,frame_start=start,frame_physical_start=physical,frame_end=end,defending_team_id=defense,attacking_team_id=attack,member_count=len(rows),actor_count=len({x['player_id'] for x in rows}),carrier_count=len({x['player_in_possession_id'] for x in rows}),linked_possession_count=len({x['associated_player_possession_event_id'] for x in rows}),declared_length=r['pressing_chain_length'],provider_outcome=r['pressing_chain_end_type'],identity_valid=reason is None,identity_reason=reason,exact_onset=exact,strict_onset=strict,phase_onset_agrees=phaseagree,onset_boundary=boundary,eligible_onset=exclusion is None,primary_exclusion_reason=exclusion,source_phase_reference_fault=any(x['phase_reference_period_consistent'] is not True for x in rows),onset_before_linked_reception=any(x['frame_start']==start and x['linked_pp_start'] is not None and start<x['linked_pp_start'] for x in rows),onset_phase_status=ps,onset_tracking_status=ts,onset_phase_index=on['context_phase_index'] if on else None,onset_phase_team_id=on['phase_team_id'] if on else None,onset_phase_type=on['phase_type'] if on else None,onset_tracking_team_id=on['possession_team_id'] if on else None,elapsed_duration_s=(end-start)/10,physical_span_s=(end-physical)/10,physical_lead_s=(start-physical)/10,annotated_union_s=union_seconds(rows,10),unannotated_gap_s=(end-start)/10-union_seconds(rows,10),pilot_selected=False,main_selected=False)
        for x in rows:members.append({**{k:x[k] for k in MEMBERS if k in x},'analysis_config_id':CONFIG_ID,'episode_id':eid})
        if exclusion is None:
            def native_status(f):
                z=cmap.get((period,f));return role_status(z['phase_team_id'],attack,z['phase_boundary_ambiguous']) if z else 'unknown'
            native=list(range(start-20,start+31));post=list(range(start,start+31));fullchain=range(start,end+1)
            e['continuous_original_role']=all(native_status(f)=='agrees' for f in native);e['chain_continuous_original_role']=all(native_status(f)=='agrees' for f in fullchain)
            for key,status in [('first_phase_change_frame','opposite'),('first_phase_gap_frame','unknown'),('first_phase_boundary_frame','ambiguous_boundary')]:e[key]=next((f for f in post if native_status(f)==status),None)
            e['first_post_context_unconfirmed_frame']=next((f for f in post if native_status(f)!='agrees'),None)
            e['first_tracking_disagreement_frame']=next((f for f in post if (z:=cmap.get((period,f))) and z['possession_team_id'] is not None and z['possession_team_id']!=attack),None)
            ss=[]
            for offset in OFFSETS:
                f=start+offset;z=cmap.get((period,f));s={c:None for c in SCHEDULE}
                if z:s.update({k:v for k,v in z.items() if k in SCHEDULE})
                present=z is not None;available=bool(z and z['valid_snapshot']);lo,hi=bounds.get(period,(0,-1));active=[x for x in rows if x['frame_start']<=f<=x['frame_end']];span=start<=f<=end
                s.update(match_id=mid,period=period,frame=f,requested_frame=f,analysis_config_id=CONFIG_ID,episode_id=eid,defending_team_id=defense,attacking_team_id=attack,relative_time_s=offset/10,physical_relative_time_s=(f-physical)/10,physical_lead_s=(start-physical)/10,present=present,geometry_available=available,missing_reason=None if available else 'outside_period' if f<lo or f>hi else 'missing' if not present else 'invalid_snapshot',phase_role_status=native_status(f),tracking_role_status=role_status(z['possession_team_id'],attack) if z else 'unknown',within_chain_span=span,active_member_count=len(active),active_actor_count=len({x['player_id'] for x in active}),logical_gap_inside_span=span and not active,physical_support=any(x['frame_physical_start'] is not None and x['frame_physical_start']<=f<=x['frame_end'] for x in rows),before_physical_onset=f<physical,is_chain_terminal_or_after=f>=end,post_context_confirmed=offset>=0 and (e['first_post_context_unconfirmed_frame'] is None or f<e['first_post_context_unconfirmed_frame']))
                if z:
                    d='home' if defense==match['home_team_id'] else 'away';a='away' if d=='home' else 'home';s['defending_detection_fraction']=z[d+'_detection_fraction'];s['attacking_detection_fraction']=z[a+'_detection_fraction']
                    pt=z['tracking_player_team_id'];gt=z['tracking_group_team_id']
                    if pt is not None and gt is not None and pt!=gt:s['tracking_role_status']='source_conflict'
                ss.append(s)
            count=sum(x['geometry_available'] for x in ss);complete=count==11;e.update(available_count=count,coverage_fraction=count/11,complete_window=complete,coverage80=count/11>=.8,tracking_agreement_sensitivity=complete and ts=='agrees',all_ball_detected=complete and all(x['ball_is_detected'] is True for x in ss),both_teams_detected50=complete and all(x['defending_detection_fraction']>=.5 and x['attacking_detection_fraction']>=.5 for x in ss),both_teams_detected80=complete and all(x['defending_detection_fraction']>=.8 and x['attacking_detection_fraction']>=.8 for x in ss),all_players_detected=complete and all(x['n_detected_players']==22 for x in ss));schedule.extend(ss)
        episodes.append(e)
    ep=typed(episodes,EPISODES).sort('match_id','pressing_chain_index');me=typed(members,MEMBERS).sort('episode_id','event_id');sc=typed(schedule,SCHEDULE).sort('episode_id','requested_frame')
    for df,keys in [(ep,['analysis_config_id','episode_id']),(me,['analysis_config_id','episode_id','event_id']),(sc,['analysis_config_id','episode_id','requested_frame'])]:unique_keys(df,keys)
    return ep,me,sc


def select_cohorts(episodes: pl.DataFrame) -> pl.DataFrame:
    """One seeded permutation per ascending match; pilot is nested in main."""
    rng=np.random.default_rng(SEED);ranks={}
    for _,g in episodes.filter(pl.col('complete_window').fill_null(False)).sort('match_id','pressing_chain_index').group_by('match_id',maintain_order=True):
        ids=g['episode_id'].to_list()
        for rank,j in enumerate(rng.permutation(len(ids)),1):ranks[ids[j]]=rank
    return episodes.with_columns(pl.col('episode_id').replace_strict(ranks,default=None,return_dtype=I).alias('selection_rank')).with_columns((pl.col('selection_rank')<=3).fill_null(False).alias('pilot_selected'),(pl.col('selection_rank')<=10).fill_null(False).alias('main_selected'))
