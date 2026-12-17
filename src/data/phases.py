"""Period-aware phase lookup; gaps are unknown, never a negative live-play label."""
import numpy as np
import polars as pl
from src.data.events import read_source, anchor_fields, timing_diagnostics
from src.data.event_schemas import PHASES

PAIRS={'build_up':'high_block','create':'medium_block','finish':'low_block','direct':'defending_direct','quick_break':'defending_quick_break','transition':'defending_transition','chaotic':'chaotic','set_play':'defending_set_play'}


def validate_phases(q: pl.DataFrame) -> None:
    """Reject interior overlap; shared endpoints are allowed and later flagged."""
    if q.filter(pl.col('frame_end')<=pl.col('frame_start')).height: raise ValueError('Nonpositive phase')
    for _,g in q.group_by('match_id','period'):
        z=g.sort('frame_start');a=z['frame_start'].to_numpy();b=z['frame_end'].to_numpy()
        if len(a)>1 and np.any(a[1:]<b[:-1]): raise ValueError('Interior phase overlap')


def ingest_phases(path, frames: pl.DataFrame, match: dict) -> pl.DataFrame:
    q=read_source(path,PHASES,match['match_id']);validate_phases(q)
    if any(q[c].null_count() for c in ['team_in_possession_id','team_in_possession_phase_type','team_out_of_possession_phase_type']):raise ValueError('Null phase identity')
    if q.filter(~pl.col('team_in_possession_id').is_in([match['home_team_id'],match['away_team_id']]) | pl.col('team_in_possession_id').is_null() | (pl.col('team_out_of_possession_phase_type')!=pl.col('team_in_possession_phase_type').replace_strict(PAIRS,default='UNSUPPORTED'))).height: raise ValueError('Phase team/taxonomy mismatch')
    return timing_diagnostics(anchor_fields(q,frames)).with_columns((~pl.col('end_anchor_exact')).alias('end_outside_stated_period')).sort('index')

CONTEXT={'context_phase_index':pl.Int64,'phase_team_id':pl.Int64,'phase_type':pl.String,'defending_phase_type':pl.String,'phase_boundary_ambiguous':pl.Boolean,'phase_closed_multiplicity':pl.UInt16,'phase_overrun':pl.Boolean,'provider_in_play_evidence':pl.Boolean,'phase_set_play':pl.Boolean}

def lookup_phases(keys: pl.DataFrame, phases: pl.DataFrame) -> pl.DataFrame:
    """Lookup only requested match/period/frame keys, using [start,end).

    Shared end=start has next-phase context and an independent ambiguity flag.
    Null/unsupported periods match no interval. Caller must restrict to extant
    native frames before interpreting positive evidence at source overruns.
    """
    validate_phases(phases);out=[];maps={}
    for key,g in phases.group_by('match_id','period'):
        z=g.sort('frame_start');maps[key]=(z['frame_start'].to_numpy(),z['frame_end'].to_numpy(),z.to_dicts())
    for r in keys.iter_rows(named=True):
        g=maps.get((r['match_id'],r['period']));value={k:None for k in CONTEXT};value.update(phase_boundary_ambiguous=False,phase_closed_multiplicity=0,phase_overrun=False)
        if g is not None:
            a,b,rows=g;f=r['frame'];j=int(np.searchsorted(a,f,side='right'))-1
            closed=int(np.searchsorted(a,f,side='right')-np.searchsorted(b,f,side='left'));value['phase_closed_multiplicity']=closed;value['phase_boundary_ambiguous']=closed>1
            if j>=0 and f<b[j]:
                p=rows[j];value.update(context_phase_index=p['index'],phase_team_id=p['team_in_possession_id'],phase_type=p['team_in_possession_phase_type'],defending_phase_type=p['team_out_of_possession_phase_type'],provider_in_play_evidence=True,phase_set_play=p['team_in_possession_phase_type']=='set_play',phase_overrun=p.get('end_outside_stated_period',False))
        out.append(value)
    return keys.hstack(pl.DataFrame(out,schema=CONTEXT)) if out else keys.hstack(pl.DataFrame(schema=CONTEXT))
