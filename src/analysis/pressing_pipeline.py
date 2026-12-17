"""Sequential, resumable empirical caller. Pilot/main/complete share checkpoints.

No model computation occurs in --dry-run. Per-episode checkpoints and cohort
consolidations require independent success records and content hashes.
"""
import argparse
from contextlib import contextmanager
from dataclasses import asdict
import hashlib,json,os,sys,tempfile,time,traceback,platform
from pathlib import Path
import numpy as np
import polars as pl
import scipy
from src.data.event_pipeline import read_product,require_success
from src.data.pipeline import publish_tables,_write_json_atomic,load_match_inventory
from src.data.schemas import unique_keys
from src.data.snapshots import load_snapshot
from src.analysis.evaluate import evaluate_snapshot,research_model,summarize,surface_arrays
from src.analysis.tables import FRAME,PLAYER,DIAG,metric_rows,validate_tables
ROOT=Path(__file__).resolve().parents[2];INPUT=ROOT/'data/derived/pressing';PROCESSED=ROOT/'data/processed'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_plan(episodes: pl.DataFrame, schedule: pl.DataFrame, ids: list[str]):
    unique_keys(episodes,['analysis_config_id','episode_id']);unique_keys(schedule,['analysis_config_id','episode_id','requested_frame'])
    if len(ids)!=len(set(ids)) or set(ids)!=set(episodes['episode_id']):raise ValueError('Selection identity mismatch')
    for e in episodes.iter_rows(named=True):
        rows=schedule.filter((pl.col('episode_id')==e['episode_id'])&(pl.col('analysis_config_id')==e['analysis_config_id'])).sort('requested_frame')
        expected=[e['frame_start']+i for i in range(-20,31,5)]
        if not e['complete_window'] or rows.height!=11 or rows['requested_frame'].to_list()!=expected or not rows['geometry_available'].all():raise ValueError('Incomplete exact schedule')
        if rows['period'].to_list()!=[e['period']]*11 or rows['match_id'].to_list()!=[e['match_id']]*11 or rows['defending_team_id'].to_list()!=[e['defending_team_id']]*11 or rows['attacking_team_id'].to_list()!=[e['attacking_team_id']]*11:raise ValueError('Fixed team/period mismatch')
        if rows['relative_time_s'].to_list()!=[i/10 for i in range(-20,31,5)]:raise ValueError('Wrong relative clock')


def preflight(cohort: str, input_root=INPUT, processed=PROCESSED):
    input_root=Path(input_root);processed=Path(processed);manifest=require_success(input_root/'diagnostics/manifest.json')
    if not manifest.get('inventory_complete'):raise ValueError('Subset Pass 2 publication cannot define complete provenance')
    inventory=load_match_inventory(ROOT/'data/raw/matches.json')
    if manifest['inventory_matches']!=inventory or manifest['selected_matches']!=inventory:raise ValueError('Changed inventory')
    required=['pilot','main','complete'];sets={c:set(manifest['cohorts'][c]['episode_ids']) for c in required}
    if not sets['pilot']<=sets['main']<=sets['complete']:raise ValueError('Non-nested selections')
    paths={input_root/'diagnostics/manifest.json',input_root/'evaluations.parquet',input_root/'diagnostics/evaluations_publication.json',processed/'diagnostics/metadata_publication.json',processed/'matches.parquet',processed/'players.parquet',processed/'participation.parquet'}
    require_success(processed/'diagnostics/metadata_publication.json');require_success(input_root/'diagnostics/evaluations_publication.json')
    for path,h in manifest['implementation_sha256'].items():
        if sha(ROOT/path)!=h:raise ValueError('Pass 2 implementation changed')
    episodes=[];schedules=[];members=[];consumed={}
    for mid in inventory:
        for product,collection in [('episodes',episodes),('schedule',schedules),('members',members)]:collection.append(read_product(input_root,mid,product));paths.add(input_root/product/f'{mid}.parquet')
        paths.add(input_root/'diagnostics'/f'{mid}_publication.json');paths.add(processed/'diagnostics'/f'{mid}_publication.json');require_success(processed/'diagnostics'/f'{mid}_publication.json')
    all_ep=pl.concat(episodes);all_sc=pl.concat(schedules);all_me=pl.concat(members)
    for c in required:
        flag='complete_window' if c=='complete' else c+'_selected'
        if set(all_ep.filter(pl.col(flag).fill_null(False))['episode_id'])!=sets[c]:raise ValueError('Manifest/ledger selection disagreement')
    for row in manifest['matches']:
        for value in row['input_provenance']:
            p=Path(value['path'])
            if p not in consumed:
                h=sha(p)
                if h!=value['sha256']:raise ValueError('Pass 2 input changed: '+str(p))
                consumed[p]=h
    for mid in sorted(all_ep.filter(pl.col('complete_window').fill_null(False))['match_id'].unique()):
        paths.add(processed/'frames'/f'{mid}.parquet');paths.add(processed/'tracking'/f'{mid}.parquet')
    consumed.update({p:sha(p) for p in paths if p not in consumed})
    code_paths=[p for folder in ['src/analysis','src/models','src/data'] for p in (ROOT/folder).glob('*.py')]
    code={str(p.relative_to(ROOT)):sha(p) for p in sorted(code_paths)}
    config={'version':'empirical_pcfrag_v1','model':asdict(research_model()),'batch_size':96,'control_rate_all_players':4.3,'weights':['fixed_15m','dynamic_15m','uniform','fixed_10m','fixed_20m','dynamic_10m','dynamic_20m'],'pointwise_min_control':.01,'aggregate_min_control':1e-6,'aggregate_min_criticality':1e-6,'residual_warning':1e-6,'probability_atol':1e-12,'coordinate_frame':'native','sampling':'Pass2 logical -2..3s 2Hz','versions':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'polars':pl.__version__},'code_sha256':code,'input_sha256':{str(p.resolve()):h for p,h in sorted(consumed.items(),key=lambda x:str(x[0]))}}
    fingerprint=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest();cid='pcfrag_v1_'+fingerprint[:16]
    selected=all_ep.filter(pl.col('episode_id').is_in(list(sets[cohort]))).sort('match_id','pressing_chain_index');schedule=all_sc.filter(pl.col('episode_id').is_in(list(sets[cohort])));validate_plan(selected,schedule,list(sets[cohort]))
    expected=schedule.select('match_id','period','requested_frame','defending_team_id').unique();planning=pl.read_parquet(input_root/'evaluations.parquet')
    if expected.join(planning,on=expected.columns,how='anti').height:raise ValueError('Planning keys missing')
    return cid,config,selected,schedule,all_me,all_ep


@contextmanager
def writer_lock(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a+b') as stream:
        stream.seek(0);stream.write(b'0');stream.flush();stream.seek(0)
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:yield
        finally:
            stream.seek(0)
            if os.name=='nt':msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)
            else:fcntl.flock(stream,fcntl.LOCK_UN)


def checkpoint_path(root: Path, episode_id: str):return root/'episodes'/episode_id.replace(':','_')


def check_checkpoint(path, episode, requested, cid):
    marker=require_success(path/'checkpoint.json')
    if marker['empirical_config_id']!=cid or marker['episode_id']!=episode['episode_id']:raise ValueError('Stale checkpoint fingerprint')
    for name,h in marker['files'].items():
        if sha(path/name)!=h:raise ValueError('Corrupt checkpoint: '+name)
    tables=[pl.read_parquet(path/name) for name in ['frame_metrics.parquet','player_metrics.parquet','evaluation_diagnostics.parquet']]
    validate_tables(*tables,episode,requested,cid);return tables


def commit_checkpoint(path, episode, requested, cid, frame, player, diag):
    validate_tables(frame,player,diag,episode,requested,cid)
    publish_tables({path/'frame_metrics.parquet':frame,path/'player_metrics.parquet':player,path/'evaluation_diagnostics.parquet':diag},marker=path/'tables_publication.json')
    files={p.name:sha(p) for p in path.glob('*') if p.suffix in ['.parquet','.npz']}
    _write_json_atomic(path/'checkpoint.json',dict(status='success',empirical_config_id=cid,episode_id=episode['episode_id'],files=files))
    check_checkpoint(path,episode,requested,cid)


def evaluate_episode_frame(episode: dict, frame: int, *, model=None, processed_dir=PROCESSED):
    """Public native case API; no implicit frame substitution or direction change."""
    snapshot=load_snapshot(episode['match_id'],episode['period'],frame,processed_dir=processed_dir)
    return evaluate_snapshot(snapshot,episode['defending_team_id'],model=model)


def evaluate_episode(episode,schedule,members,cid,path,*,save_surfaces=False,processed=PROCESSED):
    onset=load_snapshot(episode['match_id'],episode['period'],episode['frame_start'],processed_dir=processed);onsetrow=schedule.filter(pl.col('relative_time_s')==0).row(0,named=True)
    if not np.array_equal(onset.ball_position,np.array([onsetrow['ball_x'],onsetrow['ball_y']],dtype=np.float64)):raise ValueError('Onset ball differs from stored native representation')
    frames=[];players=[];diags=[];path.mkdir(parents=True,exist_ok=True)
    for observation in schedule.sort('requested_frame').iter_rows(named=True):
        timer=time.perf_counter();snapshot=onset if observation['requested_frame']==episode['frame_start'] else load_snapshot(episode['match_id'],episode['period'],observation['requested_frame'],processed_dir=processed);load_seconds=time.perf_counter()-timer
        result=evaluate_snapshot(snapshot,episode['defending_team_id']);timer=time.perf_counter();summaries=summarize(result,onset.ball_position);fr,pr,missing=metric_rows(result,summaries,episode,observation,members,cid);frames.extend(fr);players.extend(pr);diag={**{k:observation.get(k,episode.get(k)) for k in DIAG},**result.diagnostics,'empirical_config_id':cid,'status':'success','load_seconds':load_seconds,'aggregation_seconds':time.perf_counter()-timer,'chain_actors_not_candidates':','.join(map(str,sorted(missing)))};diags.append({k:diag[k] for k in DIAG})
        if save_surfaces:
            file=path/f"surfaces_{snapshot.frame}.npz";arrays=surface_arrays(result);arrays.update(empirical_config_id=np.array(cid),match_id=np.array(snapshot.match_id),period=np.array(snapshot.period),frame=np.array(snapshot.frame),defending_team_id=np.array(episode['defending_team_id']),relative_time_s=np.array(observation['relative_time_s']),onset_ball=onset.ball_position,pitch_dimensions=np.array([snapshot.pitch_length,snapshot.pitch_width]));np.savez_compressed(file,**arrays)
        if result.diagnostics['numerical_horizon_warning']:
            refined=evaluate_snapshot(snapshot,episode['defending_team_id'],model=research_model(integration_horizon=15.));high=summarize(refined,onset.ball_position);_write_json_atomic(path/f'horizon15_{snapshot.frame}.json',{'kind':'distinct_horizon_sensitivity','primary_config_id':cid,'U':15.,'primary_residual':result.diagnostics,'refined_residual':refined.diagnostics,'fixed_15m_primary':fr[0],'fixed_15m_refined':{k:v for k,v in asdict(high['fixed_15m']['summary']).items() if np.isscalar(v)}})
        del result,summaries
    frame=pl.DataFrame(frames,schema=FRAME);player=pl.DataFrame(players,schema=PLAYER);diag=pl.DataFrame(diags,schema=DIAG);commit_checkpoint(path,episode,schedule['requested_frame'].to_list(),cid,frame,player,diag)


def run(cohort='pilot',*,resume=False,dry_run=False,output_root=ROOT/'data/results/pressing'):
    cid,config,episodes,schedule,members,all_ep=preflight(cohort);root=Path(output_root)/cid;started=time.perf_counter();case=all_ep.filter(pl.col('pilot_selected')).sort('match_id','selection_rank').row(0,named=True)['episode_id']
    print(json.dumps({'cohort':cohort,'episodes':episodes.height,'frames':schedule.height,'empirical_config_id':cid,'root':str(root),'estimated_seconds_from_scratch':schedule.height*2.3}),flush=True)
    if dry_run:return root
    with writer_lock(root/'writer.lock'):
        if (root/'config.json').exists() and json.loads((root/'config.json').read_text())!=config:raise ValueError('Namespace fingerprint collision')
        _write_json_atomic(root/'config.json',config);cohort_root=root/cohort;cohort_root.mkdir(parents=True,exist_ok=True);expected=episodes['episode_id'].to_list();done=[];skipped=0
        _write_json_atomic(cohort_root/'run.json',{'status':'running','cohort':cohort,'expected_ids':expected,'empirical_config_id':cid})
        for e in episodes.iter_rows(named=True):
            eid=e['episode_id'];path=checkpoint_path(root,eid);ss=schedule.filter(pl.col('episode_id')==eid).sort('requested_frame')
            try:
                if (path/'checkpoint.json').exists():
                    if not resume:raise ValueError('Existing checkpoint; use --resume')
                    check_checkpoint(path,e,ss['requested_frame'].to_list(),cid);skipped+=1
                else:evaluate_episode(e,ss,members.filter(pl.col('episode_id')==eid).to_dicts(),cid,path,save_surfaces=eid==case)
                done.append(eid);elapsed=time.perf_counter()-started;computed=len(done)-skipped;remaining=(elapsed/computed*(len(expected)-len(done))) if computed else None
                print(f'{len(done)}/{len(expected)} {eid} cached={skipped} elapsed={elapsed:.1f}s remaining={remaining}',flush=True)
            except BaseException as exc:
                path.mkdir(parents=True,exist_ok=True);_write_json_atomic(path/'failure.json',{'status':'failed','error':str(exc),'traceback':traceback.format_exc(),'episode_id':eid});_write_json_atomic(cohort_root/'run.json',{'status':'incomplete','expected_ids':expected,'successful_ids':done,'failed_id':eid,'error':str(exc),'empirical_config_id':cid});raise
        tables=[[],[],[]]
        for e in episodes.iter_rows(named=True):
            values=check_checkpoint(checkpoint_path(root,e['episode_id']),e,schedule.filter(pl.col('episode_id')==e['episode_id'])['requested_frame'].to_list(),cid)
            for i,x in enumerate(values):tables[i].append(x)
        names=['frame_metrics','player_metrics','evaluation_diagnostics'];publish_tables({cohort_root/(name+'.parquet'):pl.concat(x) for name,x in zip(names,tables)},marker=cohort_root/'publication.json')
        _write_json_atomic(cohort_root/'run.json',{'status':'success','empirical_config_id':cid,'cohort':cohort,'expected_ids':expected,'successful_ids':done,'skipped_checkpoints':skipped,'elapsed_seconds':time.perf_counter()-started,'files':{name+'.parquet':sha(cohort_root/(name+'.parquet')) for name in names},'checkpoint_sha256':{eid:sha(checkpoint_path(root,eid)/'checkpoint.json') for eid in done},'selected_surface_episode':case})
    return root


def read_results(root: Path,cohort='pilot'):
    marker=require_success(Path(root)/cohort/'run.json');require_success(Path(root)/cohort/'publication.json')
    if set(marker['expected_ids'])!=set(marker['successful_ids']):raise ValueError('Incomplete cohort')
    for name,h in marker['files'].items():
        if sha(Path(root)/cohort/name)!=h:raise ValueError('Corrupt consolidation')
    return tuple(pl.read_parquet(Path(root)/cohort/(name+'.parquet')) for name in ['frame_metrics','player_metrics','evaluation_diagnostics'])


def run_case(episode_id: str, *, output_root=ROOT/'data/results/pressing', dry_run=False):
    """Optional full-duration case, isolated from primary denominators/results."""
    from src.data.pressing import case_schedule_frames
    cid,config,_,_,members,episodes=preflight('complete');e=episodes.filter(pl.col('episode_id')==episode_id)
    if e.height!=1 or not e['eligible_onset'][0]:raise ValueError('Case needs an eligible exact onset')
    e=e.row(0,named=True);requested=case_schedule_frames(e['frame_start'],e['frame_end']);root=Path(output_root)/cid;path=root/'cases'/episode_id.replace(':','_')
    if dry_run:return {'episode_id':episode_id,'requested_frames':requested,'root':str(path)}
    onset=load_snapshot(e['match_id'],e['period'],e['frame_start']);frames=[];players=[];diags=[];missing=[];available=[]
    with writer_lock(root/'writer.lock'):
        path.mkdir(parents=True,exist_ok=True)
        for f in requested:
            try:s=load_snapshot(e['match_id'],e['period'],f)
            except ValueError as exc:missing.append({'frame':f,'reason':str(exc)});continue
            result=evaluate_snapshot(s,e['defending_team_id']);obs={'relative_time_s':(f-e['frame_start'])/10,'requested_frame':f};fr,pr,other=metric_rows(result,summarize(result,onset.ball_position),e,obs,members.filter(pl.col('episode_id')==episode_id).to_dicts(),cid);frames.extend(fr);players.extend(pr);d={**e,**obs,**result.diagnostics,'empirical_config_id':cid,'status':'success','load_seconds':0.,'aggregation_seconds':0.,'chain_actors_not_candidates':','.join(map(str,sorted(other)))};diags.append({k:d[k] for k in DIAG});available.append(f);np.savez_compressed(path/f'surfaces_{f}.npz',**surface_arrays(result))
        commit_checkpoint(path,e,available,cid,pl.DataFrame(frames,schema=FRAME),pl.DataFrame(players,schema=PLAYER),pl.DataFrame(diags,schema=DIAG))
        _write_json_atomic(path/'case.json',{'status':'success','scope':'optional_case_only','requested_frames':requested,'available_frames':available,'missing':missing,'empirical_config_id':cid})
    return path


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--cohort',choices=['pilot','main','complete'],default='pilot');parser.add_argument('--resume',action='store_true');parser.add_argument('--dry-run',action='store_true');parser.add_argument('--output-root',type=Path,default=ROOT/'data/results/pressing');parser.add_argument('--case-episode-id');a=parser.parse_args();print(run_case(a.case_episode_id,output_root=a.output_root,dry_run=a.dry_run)) if a.case_episode_id else run(a.cohort,resume=a.resume,dry_run=a.dry_run,output_root=a.output_root)

if __name__=='__main__':main()
