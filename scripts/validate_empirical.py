"""Explicit bounded real smoke/refinement for Pass 3; no cohort resampling."""
from pathlib import Path
from dataclasses import asdict
import json,time,sys
import numpy as np
import polars as pl
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.analysis.pressing_pipeline import preflight
from src.analysis.evaluate import evaluate_snapshot,research_model,summarize,surface_arrays
from src.data.snapshots import load_snapshot


def main():
    cid,config,ep,sc,_,_=preflight('pilot');root=Path('data/results/pressing')/cid/'sensitivity';root.mkdir(parents=True,exist_ok=True);report={'empirical_config_id':cid,'scope':'bounded_smoke_and_refinement','primary_model':asdict(research_model()),'cases':[]};started=time.perf_counter()
    for mid in [1874553,1959846,1996436]:
        e=ep.filter(pl.col('match_id')==mid).sort('selection_rank').row(0,named=True);on=load_snapshot(mid,e['period'],e['frame_start']);row={'episode_id':e['episode_id'],'match_id':mid,'period':e['period'],'D':e['defending_team_id'],'dimensions':[on.pitch_length,on.pitch_width],'points':[]}
        for offset in [0,30]:
            s=load_snapshot(mid,e['period'],e['frame_start']+offset);primary=evaluate_snapshot(s,e['defending_team_id']);summ=summarize(primary,on.ball_position);indices=np.unique(np.linspace(0,len(primary.baseline.targets)-1,9,dtype=int));subset=evaluate_snapshot(s,e['defending_team_id'],targets=primary.baseline.targets[indices],batch_size=3,verify_baseline=True)
            errors={k:float(np.max(np.abs(getattr(subset.criticality,k)-getattr(primary.criticality,k)[:,indices]))) for k in ['individual_criticality','removed_defensive_control','removal_residual']};errors['p']=float(np.max(np.abs(subset.baseline.individual_control-primary.baseline.individual_control[:,indices])))
            if max(errors.values())>1e-12:raise ValueError('Real batch/reference discrepancy')
            entry={'offset':offset/10,'frame':s.frame,'detection':int(s.detected_mask.sum()),'tracking_team':s.possession_team_id,'expected_opposition':e['attacking_team_id'],'diagnostics':primary.diagnostics,'same_grid_errors':errors,'primary':{k:float(getattr(summ['fixed_15m']['summary'],k)) for k in ['defensive_control','mean_local_fragility','max_individual_criticality','dependency_concentration','local_worst_case_control','global_worst_case_control']},'refinement':{}}
            for dt in [.025,.005]:
                fine=evaluate_snapshot(s,e['defending_team_id'],model=research_model(integration_step=dt));fs=summarize(fine,on.ball_position);entry['refinement'][str(dt)]={'model':asdict(research_model(integration_step=dt)),'max_C_difference':float(np.max(abs(fine.criticality.individual_criticality-primary.criticality.individual_criticality))),'max_PD_difference':float(np.max(abs(fine.criticality.baseline_defensive_control-primary.criticality.baseline_defensive_control))),'max_player_I_difference':float(np.max(abs(fs['fixed_15m']['summary'].individual_criticality-summ['fixed_15m']['summary'].individual_criticality))),'critical_id':fs['fixed_15m']['critical_player_id'],'primary_critical_id':summ['fixed_15m']['critical_player_id'],'top_two_margin':fs['fixed_15m']['top_two_margin'],'metrics':{k:float(getattr(fs['fixed_15m']['summary'],k)) for k in entry['primary']}}
                del fine,fs
            np.savez_compressed(root/f"reference_{mid}_{s.frame}.npz",**surface_arrays(primary));row['points'].append(entry);del primary,summ
        row['paired_change']={k:row['points'][1]['primary'][k]-row['points'][0]['primary'][k] for k in row['points'][0]['primary']}
        row['paired_refinement_discrepancy']={dt:{k:(row['points'][1]['refinement'][dt]['metrics'][k]-row['points'][0]['refinement'][dt]['metrics'][k])-row['paired_change'][k] for k in row['paired_change']} for dt in ['0.025','0.005']};report['cases'].append(row);print('validated',e['episode_id'],flush=True)
    report['elapsed_seconds']=time.perf_counter()-started;(root/'smoke_refinement.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print('SAVED',root,report['elapsed_seconds'],flush=True)

if __name__=='__main__':main()
