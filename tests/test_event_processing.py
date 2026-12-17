"""Portable synthetic contracts for event/phase ingestion and fixed-team schedules."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import polars as pl
from src.data.event_schemas import EVENTS,PHASES
from src.data.events import read_source,ingest_events
from src.data.phases import ingest_phases,lookup_phases,validate_phases
from src.data.pressing import build_chains,select_cohorts,EPISODES,typed,case_schedule_frames
from src.data.pipeline import publish_tables
from src.data.event_pipeline import read_product,costs
from src.data.schemas import FRAMES


def clock(t):return f'{int(t//60):02}:{t%60:04.1f}'

class EventProcessingTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        self.match=dict(match_id=1,home_team_id=10,away_team_id=20,fps=10.)
        self.roster=pl.DataFrame({'player_id':[1,2,3,11,12],'team_id':[10,10,10,20,20]})
        frames=[]
        for f in range(70,171):
            r={k:None for k in FRAMES};r.update(match_id=1,period=1,frame=f,time_s=f/10,valid_snapshot=True,valid_ball_position=True,ball_is_detected=True,home_detection_fraction=1.,away_detection_fraction=1.,n_detected_players=22,n_extrapolated_players=0,n_unknown_detection_players=0,possession_player_id=11,possession_group='away team',possession_team_id=20);frames.append(r)
        self.frames=pl.DataFrame(frames,schema=FRAMES)
        q={k:None for k in PHASES};q.update(index=0,match_id=1,period=1,frame_start=70,frame_end=171,time_start='00:07.0',time_end='00:17.1',duration=10.1,team_in_possession_id=20,team_in_possession_phase_type='create',team_out_of_possession_phase_type='medium_block');self.q=pl.DataFrame([q],schema=PHASES)
        rows=[]
        for j,(s,e,pid) in enumerate([(100,110,11),(120,130,12)]):
            r={k:None for k in EVENTS};r.update(event_id=f'8_{j}',index=j,match_id=1,period=1,event_type_id=8,event_type='player_possession',frame_start=s,frame_end=e,time_start=clock(s/10),time_end=clock(e/10),duration=(e-s)/10,player_id=pid,team_id=20,phase_index=0,carry=False);rows.append(r)
        for j,(s,e,phys,pid,pp,step) in enumerate([(100,110,95,1,0,1),(102,110,90,2,0,1),(120,130,120,3,1,2)]):
            r={k:None for k in EVENTS};r.update(event_id=f'9_{j}',index=j+2,match_id=1,period=1,event_type_id=9,event_type='on_ball_engagement',event_subtype_id=11,event_subtype='pressing',frame_start=s,frame_end=e,frame_physical_start=phys,time_start=clock(phys/10),time_end=clock(e/10),duration=(e-phys)/10,player_id=pid,team_id=10,player_in_possession_id=11+pp,player_targeted_id=11+pp,associated_player_possession_event_id=f'8_{pp}',associated_player_possession_frame_start=100+20*pp,associated_player_possession_frame_end=110+20*pp,phase_index=0,pressing_chain=True,pressing_chain_index=0,pressing_chain_length=2,index_in_pressing_chain=step);rows.append(r)
        self.e=pl.DataFrame(rows,schema=EVENTS)

    def sources(self,e=None,q=None,frames=None):
        self.e.write_csv(self.root/'e.csv') if e is None else e.write_csv(self.root/'e.csv')
        (self.q if q is None else q).write_csv(self.root/'q.csv');f=self.frames if frames is None else frames
        ph=ingest_phases(self.root/'q.csv',f,self.match);ev=ingest_events(self.root/'e.csv',f,self.roster,ph,self.match)
        return ev,ph

    def build(self,events=None,frames=None,q=None):
        e,p=self.sources(events,q,frames);return build_chains(e,self.frames if frames is None else frames,p,self.roster,self.match)

    def test_schema_and_null_false(self):
        self.assertEqual(len(EVENTS),322);self.assertEqual(len(PHASES),44)
        e,q=self.sources();self.assertEqual(e['carry'][0],False);self.assertIsNone(e['carry'][2]);self.assertFalse(q['end_anchor_exact'][0]);self.assertEqual(q['frame_end'][0],171)

    def test_duplicate_event_and_index(self):
        for name in ['event_id','index']:
            x=self.e.with_columns(pl.when(pl.col('index')==1).then(pl.lit(self.e[name][0])).otherwise(pl.col(name)).alias(name))
            with self.assertRaises(ValueError):self.sources(x)

    def test_bad_header_numeric_boolean_nonfinite(self):
        for x in [self.e.drop('carry'),self.e.with_columns(pl.lit(float('inf')).alias('x_start'))]:
            with self.assertRaises(ValueError):self.sources(x)
        self.e.write_csv(self.root/'e.csv');txt=(self.root/'e.csv').read_text().replace('false','0');(self.root/'e.csv').write_text(txt)
        with self.assertRaises(Exception):read_source(self.root/'e.csv',EVENTS,1)

    def test_physical_logical_clocks_and_members(self):
        e,q=self.sources();r=e.filter(pl.col('event_id')=='9_0').row(0,named=True)
        self.assertEqual(r['logical_start_time_s'],10);self.assertEqual(r['physical_start_time_s'],9.5);self.assertTrue(r['source_start_clock_matches'])
        ep,me,sc=self.build();self.assertEqual(ep['member_count'][0],3);self.assertEqual(ep['declared_length'][0],2);self.assertEqual(ep['annotated_union_s'][0],2);self.assertEqual(ep['unannotated_gap_s'][0],1)
        r=sc.filter(pl.col('requested_frame')==105).row(0,named=True);self.assertEqual(r['active_actor_count'],2);self.assertEqual(r['active_member_count'],2)
        r=sc.filter(pl.col('requested_frame')==95).row(0,named=True);self.assertTrue(r['physical_support']);self.assertEqual(r['active_member_count'],0)
        self.assertTrue(sc.filter(pl.col('requested_frame')==130)['is_chain_terminal_or_after'][0])

    def test_material_chain_faults_quarantined(self):
        for col,value in [('pressing_chain_length',3),('index_in_pressing_chain',4),('player_targeted_id',999),('player_id',999),('associated_player_possession_frame_end',999),('frame_end',999)]:
            x=self.e.with_columns(pl.when(pl.col('event_id')=='9_0').then(pl.lit(value)).otherwise(pl.col(col)).alias(col));ep,me,sc=self.build(x)
            self.assertFalse(ep['identity_valid'][0]);self.assertEqual(me.height,3);self.assertEqual(sc.height,0)
        x=self.e.with_columns(pl.when(pl.col('event_id')=='9_0').then(pl.lit('regain')).otherwise(pl.col('pressing_chain_end_type')).alias('pressing_chain_end_type'))
        self.assertFalse(self.build(x)[0]['identity_valid'][0])

    def test_anticipation_and_reference_fault_not_identity(self):
        x=self.e.with_columns(pl.when(pl.col('event_id')=='9_0').then(99).otherwise(pl.col('frame_start')).alias('frame_start'))
        ep,_,sc=self.build(x);self.assertTrue(ep['eligible_onset'][0]);self.assertTrue(ep['onset_before_linked_reception'][0])
        x=self.e.with_columns(pl.when(pl.col('event_id')=='9_0').then(999).otherwise(pl.col('phase_index')).alias('phase_index'))
        ep,_,_=self.build(x);self.assertTrue(ep['source_phase_reference_fault'][0]);self.assertTrue(ep['eligible_onset'][0])

    def test_halfopen_boundary_gap_and_overlap(self):
        q=pl.concat([self.q.with_columns(pl.lit(100).alias('frame_end')),self.q.with_columns(pl.lit(1).alias('index'),pl.lit(100).alias('frame_start'))],how='vertical_relaxed')
        keys=pl.DataFrame({'match_id':[1,1,1],'period':[1,1,2],'frame':[99,100,100]});c=lookup_phases(keys,q)
        self.assertEqual(c['context_phase_index'].to_list(),[0,1,None]);self.assertTrue(c['phase_boundary_ambiguous'][1]);self.assertIsNone(c['provider_in_play_evidence'][2])
        with self.assertRaises(ValueError):validate_phases(q.with_columns(pl.when(pl.col('index')==1).then(99).otherwise(pl.col('frame_start')).alias('frame_start')))
        self.assertFalse(self.build(q=q)[0]['eligible_onset'][0])

    def test_secondhalf_source_minutes_preserved(self):
        q=self.q.with_columns(pl.lit(2).alias('period'),pl.lit('45:07.0').alias('time_start'),pl.lit(0).alias('minute_start'))
        f=self.frames.with_columns(pl.lit(2,dtype=pl.Int8).alias('period'),(pl.col('time_s')+2700).alias('time_s'))
        _,ph=self.sources(q=q,frames=f);self.assertEqual(ph['minute_start'][0],0);self.assertEqual(ph['logical_start_time_s'][0],2707)

    def test_missing_invalid_and_fixed_team(self):
        f=self.frames.filter(pl.col('frame')!=115).with_columns(pl.when(pl.col('frame')==105).then(False).otherwise(pl.col('valid_snapshot')).alias('valid_snapshot'))
        ep,_,sc=self.build(frames=f);self.assertEqual(sc.height,11);self.assertFalse(ep['complete_window'][0]);self.assertEqual(ep['available_count'][0],9);self.assertEqual(sc['defending_team_id'].unique().to_list(),[10])
        self.assertEqual(sc.filter(pl.col('requested_frame')==115)['missing_reason'][0],'missing')

    def test_native_transient_change_and_gap(self):
        for gap in [False,True]:
            q=pl.concat([self.q.with_columns(pl.lit(101).alias('frame_end')),self.q.with_columns(pl.lit(1).alias('index'),pl.lit(102 if gap else 101).alias('frame_start'),pl.lit(103).alias('frame_end'),pl.lit(20 if gap else 10).alias('team_in_possession_id')),self.q.with_columns(pl.lit(2).alias('index'),pl.lit(103).alias('frame_start'))],how='vertical_relaxed')
            ep,_,sc=self.build(q=q);self.assertTrue(ep['complete_window'][0]);self.assertFalse(ep['continuous_original_role'][0]);self.assertEqual(ep['first_post_context_unconfirmed_frame'][0],101)
            self.assertFalse(sc.filter(pl.col('requested_frame')==105)['post_context_confirmed'][0]);self.assertEqual(sc.filter(pl.col('requested_frame')==105)['defending_team_id'][0],10)

    def test_empty_fps_periodedge_point(self):
        ep,me,sc=self.build(self.e.filter(pl.col('event_type_id')==8));self.assertEqual(ep.schema,pl.Schema(EPISODES));self.assertEqual(sc.height,0)
        match={**self.match,'fps':25}
        e,q=self.sources()
        with self.assertRaises(ValueError):build_chains(e,self.frames,q,self.roster,match)
        _,_,sc=self.build(frames=self.frames.filter(pl.col('frame')>=90));self.assertEqual(sc.filter(pl.col('requested_frame')==80)['missing_reason'][0],'outside_period')
        e=self.e.with_columns(pl.when(pl.col('event_id')=='8_0').then(100).otherwise(pl.col('frame_end')).alias('frame_end'),pl.when(pl.col('event_id')=='8_0').then(0.).otherwise(pl.col('duration')).alias('duration'))
        self.sources(e)

    def test_nested_deterministic_no_outcome_selection(self):
        ep=self.build()[0];rows=[]
        for m in [2,1]:
            for c in range(12):rows.append({**ep.row(0,named=True),'match_id':m,'episode_id':f'{m}:chain:{c}','pressing_chain_index':c})
        e=typed(rows,EPISODES);a=select_cohorts(e).sort('episode_id');b=select_cohorts(e.reverse().with_columns(pl.lit('regain').alias('provider_outcome'))).sort('episode_id');self.assertEqual(a['selection_rank'].to_list(),b['selection_rank'].to_list());self.assertEqual(a['pilot_selected'].sum(),6);self.assertEqual(a['main_selected'].sum(),20);self.assertEqual(a.filter(pl.col('pilot_selected')&~pl.col('main_selected')).height,0)
        self.assertEqual(select_cohorts(typed([],EPISODES)).height,0)

    def test_case_frames_and_no_mutation(self):
        e=self.e.clone();f=self.frames.clone();self.build();self.assertTrue(e.equals(self.e));self.assertTrue(f.equals(self.frames));self.assertEqual(case_schedule_frames(100,113),[90,95,100,105,110,113,115,120,123])

    def test_publication_rerun_partial_and_consumer_guard(self):
        target=self.root/'episodes/1.parquet';mark=self.root/'diagnostics/1_publication.json';mark.parent.mkdir();df=self.build()[0]
        publish_tables({target:df},marker=mark);publish_tables({target:df},marker=mark);self.assertTrue(pl.read_parquet(target).equals(df))
        (mark.parent/'manifest.json').write_text(json.dumps({'status':'success','selected_matches':[1]}));self.assertTrue(read_product(self.root,1,'episodes').equals(df))
        mark.write_text('{"status":"partial_publication"}')
        with self.assertRaises(ValueError):read_product(self.root,1,'episodes')
        a=self.root/'a.parquet';b=self.root/'b.parquet';real=__import__('os').replace;count=[0]
        def fail(src,dst):
            if str(dst).endswith('.parquet'):
                count[0]+=1
                if count[0]==2:raise OSError('injected publication failure')
            return real(src,dst)
        with patch('src.data.pipeline.os.replace',side_effect=fail):
            with self.assertRaises(RuntimeError):publish_tables({a:df,b:df},marker=mark)
        self.assertEqual(json.loads(mark.read_text())['status'],'partial_publication')

    def test_source_conflict_and_both_team_orientations(self):
        f=self.frames.with_columns(pl.lit('home team').alias('possession_group'))
        ep,_,sc=self.build(frames=f)
        self.assertTrue(ep['eligible_onset'][0])
        self.assertEqual(ep['onset_tracking_status'][0],'source_conflict')
        self.assertTrue(all(x=='source_conflict' for x in sc['tracking_role_status']))
        match={**self.match,'home_team_id':20,'away_team_id':10}
        e,q=self.sources();ep,_,sc=build_chains(e,self.frames,q,self.roster,match)
        self.assertEqual(sc['defending_team_id'].unique().to_list(),[10])

    def test_deduplicated_cost_keeps_episode_rows(self):
        ep,_,sc=self.build()
        other=ep.with_columns(pl.lit('1:chain:1').alias('episode_id'))
        both=pl.concat([ep,other]);schedule=pl.concat([sc,sc.with_columns(pl.lit('1:chain:1').alias('episode_id'))])
        report=costs(both,schedule)['complete']
        self.assertEqual(report['requested'],22);self.assertEqual(report['unique_evaluations'],11)

    def test_enum_rejection_and_stage_failure_preserves_good_file(self):
        e=self.e.with_columns(pl.lit('unreviewed').alias('game_state'))
        with self.assertRaises(ValueError):self.sources(e)
        target=self.root/'good.parquet';mark=self.root/'mark.json';df=self.build()[0]
        publish_tables({target:df},marker=mark);before=target.read_bytes();marker=mark.read_bytes()
        with patch.object(pl.DataFrame,'write_parquet',side_effect=OSError('stage failure')):
            with self.assertRaises(OSError):publish_tables({target:df},marker=mark)
        self.assertEqual(target.read_bytes(),before);self.assertEqual(mark.read_bytes(),marker)

    def test_validation_survives_optimized_python(self):
        import subprocess,sys
        code="""
import polars as pl
from src.data.phases import validate_phases
bad=pl.DataFrame({'match_id':[1,1],'period':[1,1],'frame_start':[1,2],'frame_end':[4,5]})
try: validate_phases(bad)
except ValueError: pass
else: raise RuntimeError('validation disabled')
"""
        r=subprocess.run([sys.executable,'-B','-O','-c',code],capture_output=True,text=True)
        self.assertEqual(r.returncode,0,r.stderr)

if __name__=='__main__':unittest.main()
