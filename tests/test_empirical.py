"""Portable empirical caller tests; real match smoke is a separate explicit tool."""
from dataclasses import replace
from types import SimpleNamespace
from pathlib import Path
import json,tempfile,unittest,subprocess,sys
import numpy as np
import polars as pl
from numpy.testing import assert_allclose,assert_array_equal
from src.analysis.evaluate import evaluate_snapshot,research_model,summarize,surface_arrays
from src.analysis.tables import FRAME,PLAYER,DIAG,metric_rows,validate_tables
from src.analysis.pressing_pipeline import validate_plan,commit_checkpoint,check_checkpoint
from src.models import pitch_control as pc,fragility as fg


def snapshot():
    rng=np.random.default_rng(123)
    return SimpleNamespace(match_id=1,period=1,frame=100,pitch_length=10.,pitch_width=8.,player_ids=np.arange(100,122,dtype=np.int64),team_ids=np.array([10]*11+[20]*11),goalkeeper_mask=np.array([i in [0,11] for i in range(22)]),positions=rng.normal(0,2,(22,2)),velocities=rng.normal(0,.3,(22,2)),ball_position=np.array([0.,0.]),home_team_id=10,away_team_id=20)

class EmpiricalTests(unittest.TestCase):
    def setUp(self):self.s=snapshot();self.model=research_model(integration_step=.025)
    def result(self,**kw):return evaluate_snapshot(self.s,10,model=self.model,**kw)
    def test_split_unsplit_public_reference_nonuniform(self):
        a=self.result(batch_size=3);b=self.result(batch_size=96)
        for name in ['individual_control','residual']:assert_array_equal(getattr(a.baseline,name),getattr(b.baseline,name))
        for name in ['individual_criticality','removed_defensive_control','removal_residual']:assert_allclose(getattr(a.criticality,name),getattr(b.criticality,name),atol=1e-12,rtol=0)
        reference=pc.calculate_pitch_control(self.s.positions,self.s.velocities,self.s.ball_position,a.baseline.targets,np.full(22,4.3),self.model,store_cumulative_hazards=True)
        c=fg.calculate_individual_criticality(reference.cumulative_hazards,reference.individual_control,self.s.team_ids==10,self.s.goalkeeper_mask);assert_allclose(c.individual_criticality,a.criticality.individual_criticality,atol=1e-12,rtol=0)
        w=np.arange(1,len(a.baseline.targets)+1)**2;z=fg.aggregate_spatial_fragility(c,reference.individual_control,w)
        assert_allclose(z.mean_local_fragility,np.average(c.individual_criticality.max(0),weights=w),atol=1e-12,rtol=0)
        self.assertIsNone(a.baseline.cumulative_hazards);self.assertFalse(any(k in surface_arrays(a) for k in ['H','survival','cumulative_hazards']))
    def test_fixed_dynamic_episode_centers_and_current_ball(self):
        r=self.result();a=summarize(r,self.s.ball_position)
        for bw in [10,15,20]:
            assert_array_equal(a[f'fixed_{bw}m']['weights'],a[f'dynamic_{bw}m']['weights'])
            self.assertEqual(a[f'fixed_{bw}m']['summary'].defensive_control,a[f'dynamic_{bw}m']['summary'].defensive_control)
        other=summarize(r,np.array([4.,3.]));self.assertFalse(np.array_equal(other['fixed_15m']['weights'],a['fixed_15m']['weights']));assert_array_equal(other['dynamic_15m']['weights'],a['dynamic_15m']['weights'])
        s=snapshot();s.ball_position=np.array([4.,3.]);later=evaluate_snapshot(s,10,model=self.model);assert_array_equal(summarize(later,np.array([0.,0.]))['fixed_15m']['weights'],a['fixed_15m']['weights']);self.assertFalse(np.array_equal(later.baseline.individual_control,r.baseline.individual_control))
    def test_roles_permutation_and_unchanged(self):
        r=self.result();original=self.s.positions.copy();order=np.random.default_rng(2).permutation(22);s=snapshot()
        for c in ['player_ids','team_ids','goalkeeper_mask','positions','velocities']:setattr(s,c,getattr(s,c)[order])
        p=evaluate_snapshot(s,10,model=self.model);assert_allclose(r.local_fragility,p.local_fragility,atol=1e-12,rtol=0);assert_array_equal(original,self.s.positions)
        away=evaluate_snapshot(self.s,20,model=self.model);self.assertEqual(len(away.criticality.defender_indices),10);self.assertTrue(np.all(self.s.team_ids[away.criticality.defender_indices]==20))
    def test_invalid_snapshots_batch_domains(self):
        for name,value in [('positions',self.s.positions.astype(np.float32)),('player_ids',np.arange(21)),('goalkeeper_mask',np.ones(22,dtype=bool))]:
            s=snapshot();setattr(s,name,value)
            with self.assertRaises(ValueError):evaluate_snapshot(s,10,model=self.model)
        for batch in [0,-1,True,1.2]:
            with self.assertRaises(ValueError):self.result(batch_size=batch)
    def test_residual_warning_is_not_rejection(self):
        a=evaluate_snapshot(self.s,10,model=research_model(integration_horizon=.01));self.assertTrue(a.diagnostics['numerical_horizon_warning']);assert_allclose(a.baseline.individual_control.sum(0)+a.baseline.residual,1,atol=1e-12,rtol=0)
    def test_plan_validation(self):
        e=dict(analysis_config_id='a',episode_id='e',match_id=1,period=1,defending_team_id=10,attacking_team_id=20,frame_start=100,complete_window=True);ep=pl.DataFrame([e]);rows=[{**e,'requested_frame':100+i,'relative_time_s':i/10,'geometry_available':True} for i in range(-20,31,5)];s=pl.DataFrame(rows);validate_plan(ep,s,['e'])
        for bad in [s.head(10),pl.concat([s,s.head(1)]),s.with_columns(pl.lit(2).alias('period')),s.with_columns(pl.lit(20).alias('defending_team_id')),s.with_columns(pl.lit(0.).alias('relative_time_s'))]:
            with self.assertRaises(ValueError):validate_plan(ep,bad,['e'])
    def tables(self):
        r=self.result();e=dict(analysis_config_id='a',episode_id='e',match_id=1,period=1,defending_team_id=10,attacking_team_id=20,frame_start=100);o={**e,'requested_frame':100,'relative_time_s':0.,'phase_role_status':'agrees','tracking_role_status':'unknown','physical_support':True,'active_actor_count':1};members=[dict(player_id=101,frame_start=90,frame_end=100,frame_physical_start=85)]*2
        fr,pr,missing=metric_rows(r,summarize(r,self.s.ball_position),e,o,members,'c');d={**o,**r.diagnostics,'empirical_config_id':'c','status':'success','load_seconds':0.,'aggregation_seconds':0.,'chain_actors_not_candidates':''};df=pl.DataFrame([{k:d[k] for k in DIAG}],schema=DIAG)
        return e,pl.DataFrame(fr,schema=FRAME),pl.DataFrame(pr,schema=PLAYER),df
    def test_tables_members_and_checkpoint_roundtrip(self):
        e,f,p,d=self.tables();validate_tables(f,p,d,e,[100],'c');self.assertEqual(f.height,7);self.assertEqual(p.height,70);self.assertEqual(p.filter(pl.col('player_id')==101)['is_active_logical_presser'].sum(),7)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp);commit_checkpoint(path,e,[100],'c',f,p,d);values=check_checkpoint(path,e,[100],'c');self.assertTrue(values[0].equals(f))
            with self.assertRaises(ValueError):check_checkpoint(path,e,[100],'different')
            (path/'frame_metrics.parquet').write_bytes(b'corrupt')
            with self.assertRaises(ValueError):check_checkpoint(path,e,[100],'c')
    def test_incomplete_tables_never_success(self):
        e,f,p,d=self.tables()
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            with self.assertRaises(ValueError):commit_checkpoint(path,e,[100],'c',f.head(6),p,d)
            self.assertFalse((path/'checkpoint.json').exists())
    def test_partial_neighbor_does_not_destroy_good_checkpoint(self):
        e,f,p,d=self.tables()
        with tempfile.TemporaryDirectory() as tmp:
            good=Path(tmp)/'one';bad=Path(tmp)/'two';commit_checkpoint(good,e,[100],'c',f,p,d)
            with self.assertRaises(ValueError):commit_checkpoint(bad,e,[100],'c',f,p.head(1),d)
            self.assertEqual(check_checkpoint(good,e,[100],'c')[0].height,7)
    def test_ties_undefined_and_actual_dimensions(self):
        s=snapshot();s.positions[:]=0.;s.velocities[:]=0.
        r=evaluate_snapshot(s,10,model=self.model);z=summarize(r,s.ball_position)['fixed_15m']
        self.assertEqual(z['critical_player_id'],101);self.assertEqual(z['top_two_margin'],0.)
        s.positions[:]=10000.;r=evaluate_snapshot(s,10,model=self.model);z=summarize(r,s.ball_position)['fixed_15m']
        self.assertIsNone(z['critical_player_id']);self.assertTrue(np.isnan(z['summary'].dependency_concentration));self.assertTrue(np.isnan(z['summary'].replacement_capacity).all())
        from src.models.pitch_control import init_grid
        self.assertEqual(init_grid(104,68,2.5).shape,(28,42));self.assertEqual(init_grid(106,68,2.5).shape,(28,43))

    def test_optimized_guards(self):
        code="from src.analysis.evaluate import evaluate_snapshot;\ntry: evaluate_snapshot(None,10)\nexcept (ValueError,AttributeError): pass\nelse: raise RuntimeError('guard disabled')"
        self.assertEqual(subprocess.run([sys.executable,'-B','-O','-c',code]).returncode,0)

    def test_two_stage_resume_and_interrupted_neighbor(self):
        from unittest.mock import patch
        from src.analysis.pressing_pipeline import run,checkpoint_path,read_results
        e,f,p,d=self.tables();e.update(selection_rank=1,pilot_selected=True)
        other={**e,'episode_id':'e2','selection_rank':2,'pilot_selected':False}
        all_ep=pl.DataFrame([e,other]);obs=pl.DataFrame([{**e,'requested_frame':100}])
        def plan(cohort):
            selected=all_ep.head(1) if cohort=='pilot' else all_ep
            schedules=pl.concat([obs.with_columns(pl.lit(x).alias('episode_id')) for x in selected['episode_id']])
            return 'c',{},selected,schedules,pl.DataFrame({'episode_id':['e','e2']}),all_ep
        calls=[]
        def fake(episode,schedule,members,cid,path,**kwargs):
            eid=episode['episode_id'];calls.append(eid)
            values=[x.with_columns(pl.lit(eid).alias('episode_id')) for x in [f,p,d]]
            commit_checkpoint(path,episode,[100],cid,*values)
        with tempfile.TemporaryDirectory() as tmp,patch('src.analysis.pressing_pipeline.preflight',side_effect=plan):
            with patch('src.analysis.pressing_pipeline.evaluate_episode',side_effect=fake):
                root=run('pilot',output_root=Path(tmp))
            saved=(root/'pilot/frame_metrics.parquet').read_bytes()
            with patch('src.analysis.pressing_pipeline.evaluate_episode',side_effect=RuntimeError('interrupted second episode')):
                with self.assertRaises(RuntimeError):run('main',resume=True,output_root=Path(tmp))
            self.assertEqual((root/'pilot/frame_metrics.parquet').read_bytes(),saved)
            self.assertEqual(json.loads((root/'main/run.json').read_text())['status'],'incomplete')
            with patch('src.analysis.pressing_pipeline.evaluate_episode',side_effect=fake):
                run('main',resume=True,output_root=Path(tmp))
                run('main',resume=True,output_root=Path(tmp))
            self.assertEqual(calls,['e','e2']);self.assertEqual(read_results(root,'main')[0].height,14)

    def test_preflight_partial_and_subset_rejected_without_match_data(self):
        from src.analysis.pressing_pipeline import preflight
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'diagnostics').mkdir()
            for status,complete in [('partial_publication',True),('success',False)]:
                (root/'diagnostics/manifest.json').write_text(json.dumps({'status':status,'inventory_complete':complete}))
                with self.assertRaises(ValueError):preflight('pilot',root,root)

if __name__=='__main__':unittest.main()
