"""Independent event/phase publication CLI; never runs numerical models.

Run: python -B -m src.data.event_pipeline [--match-id ID ...] [--dry-run].
A subset publication explicitly records its coverage. All transforms are staged
before existing destinations are replaced. Consumers must check the global and
match publication records because replacement across files is not a transaction.
"""
import argparse
import hashlib
import json
import tempfile
import time
from pathlib import Path
import numpy as np
import polars as pl
from src.data.events import ingest_events
from src.data.phases import ingest_phases
from src.data.pressing import build_chains,select_cohorts,CONFIG_ID,SEED,OFFSETS
from src.data.pipeline import load_match_inventory,publish_tables,_write_json_atomic
from src.data.schemas import unique_keys
ROOT=Path(__file__).resolve().parents[2]


def require_success(path: Path) -> dict:
    value=json.loads(path.read_text(encoding='utf-8'))
    if value.get('status')!='success':raise ValueError(f'Incomplete publication: {path}')
    return value


def read_product(root: Path, match_id: int, product: str) -> pl.DataFrame:
    """Guard new-product consumption against mixed/partial publication."""
    manifest=require_success(root/'diagnostics/manifest.json')
    if match_id not in manifest['selected_matches']:raise ValueError('Match not in manifest')
    require_success(root/'diagnostics'/f'{match_id}_publication.json')
    if product in ('events','phases'):
        row=next(x for x in manifest['matches'] if x['match_id']==match_id)
        return pl.read_parquet(row['output_paths'][product])
    return pl.read_parquet(root/product/f'{match_id}.parquet')


def fingerprint(path: Path) -> dict:
    stat=path.stat();return {'path':str(path.resolve()),'bytes':stat.st_size,'mtime_ns':stat.st_mtime_ns,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}


def costs(ep: pl.DataFrame, schedule: pl.DataFrame) -> dict:
    out={};keys=['match_id','period','requested_frame','defending_team_id']
    for name,expr in [('eligible',pl.col('eligible_onset')),('complete',pl.col('complete_window')),('pilot',pl.col('pilot_selected')),('main',pl.col('main_selected')),('continuous_role',pl.col('complete_window')&pl.col('continuous_original_role')),('tracking_agreement',pl.col('tracking_agreement_sensitivity'))]:
        ids=ep.filter(expr.fill_null(False))['episode_id'];s=schedule.filter(pl.col('episode_id').is_in(ids.to_list()));good=s.filter(pl.col('geometry_available'));n=good.select(keys).unique().height
        out[name]={'episodes':len(ids),'requested':s.height,'available':good.height,'unique_evaluations':n,'estimated_seconds':n*2.3,'episode_ids':ids.to_list(),'one_hz_unique':good.filter((pl.col('relative_time_s')*10).round().cast(pl.Int64)%10==0).select(keys).unique().height}
    return out


def _run(match_ids=None, *, raw_dir=ROOT/'data/raw', processed_dir=ROOT/'data/processed', output_root=ROOT/'data/derived/pressing', dry_run=False):
    """Inventory-driven one-match transforms, staged validation, independent publish."""
    start=time.perf_counter();raw=Path(raw_dir);processed=Path(processed_dir);out=Path(output_root);ids=load_match_inventory(raw/'matches.json');selected=ids if match_ids is None else sorted(set(match_ids))
    if not selected or not set(selected)<=set(ids):raise ValueError('Invalid match selection')
    require_success(processed/'diagnostics/metadata_publication.json')
    metadata=pl.read_parquet(processed/'matches.parquet');roster=pl.read_parquet(processed/'players.parquet')
    config={'analysis_config_id':CONFIG_ID,'seed':SEED,'numpy':np.__version__,'offset_frames':OFFSETS,'fps':10,'phase_end':'exclusive','event_discrete_end':'inclusive','primary':'complete_geometry','sample_counts':[3,10],'native_role_continuity':True}
    implementation={str(p.relative_to(ROOT)):fingerprint(p)['sha256'] for p in [Path(__file__),ROOT/'src/data/events.py',ROOT/'src/data/phases.py',ROOT/'src/data/pressing.py',ROOT/'src/data/event_schemas.py']}
    report={'implementation_sha256':implementation,'status':'staging','inventory_matches':ids,'selected_matches':selected,'inventory_complete':selected==ids,'config':config,'config_sha256':hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest(),'matches':[]}
    with tempfile.TemporaryDirectory(prefix='event-pipeline-') as tmp:
        stage=Path(tmp);ledgers=[]
        for mid in selected:
            t=time.perf_counter();marker=processed/'diagnostics'/f'{mid}_publication.json';require_success(marker)
            match=metadata.filter(pl.col('match_id')==mid)
            if match.height!=1:raise ValueError('Missing/duplicate metadata')
            match=match.row(0,named=True);people=roster.filter(pl.col('match_id')==mid);frames=pl.read_parquet(processed/'frames'/f'{mid}.parquet');unique_keys(frames,['match_id','frame'])
            evpath=raw/str(mid)/f'{mid}_dynamic_events.csv';phpath=raw/str(mid)/f'{mid}_phases_of_play.csv'
            inputs=[evpath,phpath,processed/'frames'/f'{mid}.parquet',processed/'matches.parquet',processed/'players.parquet',processed/'participation.parquet',marker,processed/'diagnostics/metadata_publication.json']
            provenance=[fingerprint(p) for p in inputs]
            phases=ingest_phases(phpath,frames,match);events=ingest_events(evpath,frames,people,phases,match);ep,me,sc=build_chains(events,frames,phases,people,match);ledgers.append(ep)
            for name,df in [('events',events),('phases',phases),('episodes',ep),('members',me),('schedule',sc)]:
                path=stage/f'{mid}_{name}.parquet';df.write_parquet(path);back=pl.read_parquet(path)
                if not df.equals(back) or df.schema!=back.schema:raise ValueError('Stage readback mismatch')
            row={'match_id':mid,'events':events.height,'phases':phases.height,'obes':events.filter(pl.col('event_type_id')==9).height,'chains':ep.height,'members':me.height,'eligible':int(ep['eligible_onset'].sum()),'complete':int(ep['complete_window'].sum()),'scheduled':sc.height,'available':int(sc['geometry_available'].sum()),'phase_end_exceptions':phases.filter(~pl.col('end_anchor_exact')).height,'phase_reference_period_faults':events.filter(pl.col('phase_reference_period_consistent')==False).height,'unknown_actor_rows':events.filter(~pl.col('actor_roster_resolved')).height,'quarantine':ep.filter(~pl.col('identity_valid')).select('episode_id','identity_reason').to_dicts(),'exclusions':ep.group_by('primary_exclusion_reason').len().to_dicts(),'input_provenance':provenance,'seconds':time.perf_counter()-t}
            row['output_paths']={name:str(((processed/name if name in ['events','phases'] else out/name)/f'{mid}.parquet').resolve()) for name in ['events','phases','episodes','members','schedule']}
            report['matches'].append(row);print(f"{mid}: chains={ep.height} eligible={row['eligible']} complete={row['complete']}",flush=True)
        all_ep=select_cohorts(pl.concat(ledgers));schedules=[]
        for mid in selected:
            ep=all_ep.filter(pl.col('match_id')==mid);ep.write_parquet(stage/f'{mid}_episodes.parquet');schedules.append(pl.read_parquet(stage/f'{mid}_schedule.parquet'))
        all_sc=pl.concat(schedules);report['cohorts']=costs(all_ep,all_sc);report['selection']=all_ep.filter(pl.col('selection_rank').is_not_null()).select('match_id','pressing_chain_index','episode_id','selection_rank','pilot_selected','main_selected').to_dicts()
        report['sensitivity']={c:int(all_ep[c].fill_null(False).sum()) for c in ['continuous_original_role','chain_continuous_original_role','all_ball_detected','both_teams_detected50','both_teams_detected80','all_players_detected','coverage80']}
        report['cohort_composition']={name:all_ep.filter(expr.fill_null(False)).group_by('defending_team_id','onset_phase_type','provider_outcome').len().sort('defending_team_id','onset_phase_type').to_dicts() for name,expr in [('complete',pl.col('complete_window')),('pilot',pl.col('pilot_selected')),('main',pl.col('main_selected'))]}
        report['negative_samples_physical_support']=all_sc.filter((pl.col('relative_time_s')<0)&pl.col('physical_support')).height
        report['terminal_within_3s']=all_ep.filter(pl.col('eligible_onset')&(pl.col('elapsed_duration_s')<=3)).height
        # Detect source/publication changes before replacing any destination.
        for row in report['matches']:
            for p in row['input_provenance']:
                if fingerprint(Path(p['path']))!=p:raise ValueError('Input provenance changed during run')
        if not dry_run:
            diag=out/'diagnostics';diag.mkdir(parents=True,exist_ok=True);_write_json_atomic(diag/'manifest.json',{**report,'status':'publishing'})
            try:
                for row in report['matches']:
                    mid=row['match_id'];tables={}
                    for name in ['events','phases','episodes','members','schedule']:
                        target=(processed/name if name in ['events','phases'] else out/name)/f'{mid}.parquet';tables[target]=pl.read_parquet(stage/f'{mid}_{name}.parquet')
                    publish_tables(tables,marker=diag/f'{mid}_publication.json');_write_json_atomic(diag/f'{mid}_report.json',row)
            except Exception:
                _write_json_atomic(diag/'manifest.json',{**report,'status':'partial_publication'});raise
            evaluation_keys=all_sc.filter(pl.col('geometry_available')).join(all_ep.select('episode_id','complete_window','pilot_selected','main_selected'),on='episode_id',how='left',validate='m:1').group_by('match_id','period','requested_frame','defending_team_id').agg(pl.col('episode_id').n_unique().alias('episode_count'),pl.col('complete_window').any(),pl.col('pilot_selected').any(),pl.col('main_selected').any()).sort('match_id','period','requested_frame','defending_team_id')
            publish_tables({out/'evaluations.parquet':evaluation_keys},marker=diag/'evaluations_publication.json')
            report['evaluation_manifest']=str((out/'evaluations.parquet').resolve())
            report['status']='success';report['elapsed_seconds']=time.perf_counter()-start;_write_json_atomic(diag/'manifest.json',report)
        else:report['status']='dry_run';report['elapsed_seconds']=time.perf_counter()-start
    return report


def run(match_ids=None, **kwargs):
    """Record failed attempts separately; leave previous good tables intact on staging failure."""
    try:return _run(match_ids,**kwargs)
    except Exception as exc:
        out=Path(kwargs.get('output_root',ROOT/'data/derived/pressing'))/'diagnostics'
        out.mkdir(parents=True,exist_ok=True)
        _write_json_atomic(out/'last_failure.json',{'status':'failed_attempt','selected_matches':match_ids,'error_type':type(exc).__name__,'error':str(exc)})
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--match-id',type=int,nargs='+');p.add_argument('--raw-dir',type=Path,default=ROOT/'data/raw');p.add_argument('--processed-dir',type=Path,default=ROOT/'data/processed');p.add_argument('--output-root',type=Path,default=ROOT/'data/derived/pressing');p.add_argument('--dry-run',action='store_true');a=p.parse_args()
    report=run(a.match_id,raw_dir=a.raw_dir,processed_dir=a.processed_dir,output_root=a.output_root,dry_run=a.dry_run);print(json.dumps({k:v for k,v in report.items() if k in ['status','inventory_complete','elapsed_seconds','sensitivity']},indent=2))

if __name__=='__main__':main()
