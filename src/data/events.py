"""Raw-preserving event ingestion. IDs are match-local; coordinates remain unmodified."""
import csv
import hashlib
from io import BytesIO, StringIO
from pathlib import Path
import polars as pl
from src.data.event_schemas import EVENTS, PHASES, SOURCE_ENUMS
from src.data.schemas import unique_keys


def read_source(path: Path | bytes, schema: dict, match_id: int) -> pl.DataFrame:
    """Enforce identical UTF-8 CSV validation for a local path or in-memory bytes.

    Byte inputs retain their SHA-256 and canonical provider basename. Remote URL
    and revision provenance are recorded separately by the acquiring source.
    """
    raw = path if isinstance(path, bytes) else Path(path).read_bytes()
    name = (f'{match_id}_dynamic_events.csv' if list(schema)==list(EVENTS) else f'{match_id}_phases_of_play.csv') if isinstance(path, bytes) else Path(path).name
    with StringIO(raw.decode('utf-8'), newline='') as stream:
        reader = csv.reader(stream)
        if next(reader, None) != list(schema):
            raise ValueError(f'Unexpected ordered header: {name}')
        bool_indices=[i for i,t in enumerate(schema.values()) if t==pl.Boolean]
        for number, row in enumerate(reader, 1):
            if len(row) != len(schema):
                raise ValueError(f'Malformed data row {number}: {name}')
            if any(row[i] not in ('','true','false','True','False') for i in bool_indices):
                raise ValueError(f'Non-Boolean source flag at row {number}')
    df = pl.read_csv(BytesIO(raw), schema=schema)
    if not df.height or df['match_id'].null_count() or df['match_id'].unique().to_list() != [match_id]:
        raise ValueError('Empty source or conflicting match identity')
    unique_keys(df, ['match_id', 'index'])
    if 'event_id' in schema:
        unique_keys(df, ['match_id', 'event_id'])
    required = ['period','frame_start','frame_end','duration','index']
    if any(df[c].null_count() for c in required):
        raise ValueError('Null source timing/key')
    if df.filter(~pl.col('period').is_in([1,2]) | (pl.col('frame_start')<0) | (pl.col('frame_end')<pl.col('frame_start')) | (pl.col('duration')<0) | (pl.col('index')<0)).height:
        raise ValueError('Invalid source interval/domain')
    for c,t in schema.items():
        if t.is_numeric() and df.filter(pl.col(c).is_not_null() & ~pl.col(c).is_finite()).height:
            raise ValueError(f'Nonfinite {c}')
    for c,allowed in SOURCE_ENUMS['events' if list(schema)==list(EVENTS) else 'phases'].items():
        if df.filter(pl.col(c).is_not_null() & ~pl.col(c).is_in(allowed)).height:raise ValueError(f'Unreviewed source enum: {c}')
    return df.with_columns(pl.Series('source_row_number', range(1,df.height+1),dtype=pl.UInt32),pl.lit(name).alias('source_file'),pl.lit(hashlib.sha256(raw).hexdigest()).alias('source_sha256'),pl.lit('skillcorner_observed_20261216_v1').alias('source_schema_version'))


def anchor_fields(df: pl.DataFrame, frames: pl.DataFrame) -> pl.DataFrame:
    """Exact period-aware clocks, never inferred offsets; retain all raw anchors."""
    for anchor,label in [('frame_start','logical_start'),('frame_end','end'),('frame_physical_start','physical_start')]:
        if anchor not in df.columns: continue
        right=frames.select(pl.col('period').cast(pl.Int64),pl.col('frame').alias(anchor),pl.col('time_s').alias(label+'_time_s'),pl.lit(True).alias(label+'_anchor_exact'))
        df=df.join(right,on=['period',anchor],how='left',validate='m:1').with_columns(pl.when(pl.col(anchor).is_not_null()).then(pl.col(label+'_anchor_exact').fill_null(False)).otherwise(None).alias(label+'_anchor_exact'))
    return df


def ingest_events(path: Path, frames: pl.DataFrame, roster: pl.DataFrame, phases: pl.DataFrame, match: dict) -> pl.DataFrame:
    """Preserve 322 fields and qualify actor/link/reference identities separately.

    OBE recipients can be future carriers. A retrospective phase fault does not
    invalidate a coherent linked identity or independent contemporaneous context.
    """
    e=read_source(path,EVENTS,match['match_id'])
    if any(e[c].null_count() for c in ['team_id','player_id','event_type_id','event_type']): raise ValueError('Null actor/type identity')
    types={1:'off_ball_run',7:'passing_option',8:'player_possession',9:'on_ball_engagement'}
    if e.filter(~pl.col('team_id').is_in([match['home_team_id'],match['away_team_id']]) | pl.col('team_id').is_null() | (pl.col('event_type')!=pl.col('event_type_id').replace_strict(types,default='UNSUPPORTED'))).height:
        raise ValueError('Unsupported event enum/team')
    subtypes={1:'behind',2:'coming_short',3:'cross_receiver',4:'dropping_off',5:'overlap',6:'pulling_half_space',7:'pulling_wide',8:'run_ahead_of_the_ball',9:'support',10:'underlap',11:'pressing',12:'pressure',13:'counter_press',14:'recovery_press',15:'other'}
    if e.filter(pl.col('event_subtype_id').is_not_null() & (pl.col('event_subtype')!=pl.col('event_subtype_id').replace_strict(subtypes,default='UNSUPPORTED'))).height: raise ValueError('Unsupported subtype')
    if e.filter(((pl.col('event_type_id')==9)&~pl.col('event_subtype').is_in(list(subtypes.values())[10:]).fill_null(False)) | ((pl.col('event_type_id')==1)&~pl.col('event_subtype').is_in(list(subtypes.values())[:10]).fill_null(False))).height:raise ValueError('Missing/unsupported subtype')
    people=dict(roster.select('player_id','team_id').iter_rows()); events={r['event_id']:r for r in e.iter_rows(named=True)}; phase_map={r['index']:r for r in phases.iter_rows(named=True)}
    native_keys=set(frames.select('period','frame').iter_rows())
    flags=[]
    for r in e.iter_rows(named=True):
        pp=events.get(r['associated_player_possession_event_id']); actor=people.get(r['player_id']); carrier=people.get(r['player_in_possession_id']); target=people.get(r['player_targeted_id']); ph=phase_map.get(r['phase_index'])
        link=None if r['associated_player_possession_event_id'] is None else bool(pp and pp['event_type_id']==8 and pp['period']==r['period'] and (pp['period'],pp['frame_start']) in native_keys and (pp['period'],pp['frame_end']) in native_keys and pp['player_id']==r['player_in_possession_id'] and pp['frame_start']==r['associated_player_possession_frame_start'])
        valid=actor==r['team_id']
        if r['event_type_id']==9:
            valid=valid and link is True and target==carrier and r['player_targeted_id']==r['player_in_possession_id'] and carrier in (match['home_team_id'],match['away_team_id']) and carrier!=r['team_id'] and pp['team_id']==carrier and pp['frame_end']==r['associated_player_possession_frame_end'] and pp['end_type']==r['associated_player_possession_end_type'] and r['frame_physical_start'] is not None and r['frame_physical_start']<=r['frame_start']
        flags.append({'actor_roster_resolved':actor is not None,'actor_team_consistent':actor==r['team_id'],'carrier_roster_resolved':carrier is not None,'target_roster_resolved':target is not None,'linked_possession_consistent':link,'linked_pp_start':pp['frame_start'] if pp else None,'linked_pp_end':pp['frame_end'] if pp else None,'linked_opposition_team_id':carrier,'identity_valid':bool(valid),'phase_reference_exists':ph is not None,'phase_reference_period_consistent':None if ph is None else ph['period']==r['period']})
    schema={'actor_roster_resolved':pl.Boolean,'actor_team_consistent':pl.Boolean,'carrier_roster_resolved':pl.Boolean,'target_roster_resolved':pl.Boolean,'linked_possession_consistent':pl.Boolean,'linked_pp_start':pl.Int64,'linked_pp_end':pl.Int64,'linked_opposition_team_id':pl.Int64,'identity_valid':pl.Boolean,'phase_reference_exists':pl.Boolean,'phase_reference_period_consistent':pl.Boolean}
    e=e.hstack(pl.DataFrame(flags,schema=schema))
    for column,expected in [('associated_off_ball_run_event_id',1),('targeted_passing_option_event_id',7),('affected_line_breaking_passing_option_id',7)]:
        e=e.with_columns(pl.Series(column+'_resolved',[None if r[column] is None else bool(events.get(r[column]) and events[r[column]]['event_type_id']==expected and events[r[column]]['period']==r['period']) for r in e.iter_rows(named=True)],dtype=pl.Boolean))
    return timing_diagnostics(anchor_fields(e,frames)).sort('index')


def timing_diagnostics(df: pl.DataFrame) -> pl.DataFrame:
    """Compare raw clock/duration with the applicable anchor without repairing them."""
    def seconds(text):
        if text is None:return None
        try:return sum(float(x)*60**i for i,x in enumerate(text.split(':')[::-1]))
        except (TypeError,ValueError) as exc:raise ValueError('Malformed clock') from exc
    start=pl.col('logical_start_time_s')
    if 'event_type_id' in df.columns:
        start=pl.when(pl.col('event_type_id')==9).then(pl.col('physical_start_time_s')).otherwise(start)
    return df.with_columns(((pl.col('time_start').map_elements(seconds,return_dtype=pl.Float64)-start).abs()<=1e-8).alias('source_start_clock_matches'),((pl.col('time_end').map_elements(seconds,return_dtype=pl.Float64)-pl.col('end_time_s')).abs()<=1e-8).alias('source_end_clock_matches'),((pl.col('duration')-(pl.col('end_time_s')-start)).abs()<=1e-8).alias('source_duration_matches'))
