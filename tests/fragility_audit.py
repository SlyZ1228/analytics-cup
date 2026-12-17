"""Bounded fragility audit; run from the repository root, no plots/data writes.

python -B tests/fragility_audit.py --output <scratch-directory> --phase before
python -B tests/fragility_audit.py --output <same-directory> --phase after
python -B tests/fragility_audit.py --output <scratch-directory> --performance-step .01
python -B tests/fragility_audit.py --output <scratch-directory> --readiness-smoke

All numerical calls use ordinary imports without injected module globals.
The before/after modes capture and compare the code present when invoked;
contract probes assert the approved validation behavior.
"""
import argparse
from dataclasses import asdict, fields, replace
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
from time import perf_counter
import warnings

import numpy as np
from scipy.integrate import quad

ROOT=Path.cwd()
sys.path.insert(0,str(ROOT))
from src.models import pitch_control as pc
from src.models import fragility as fg
# Independent scalar equations already verified against quad of h in baseline tests.
sys.path.insert(0,str(ROOT/'tests'))
from pitch_control_audit import scalar_H, scalar_h, oracle


def stat(x):
    a=np.asarray(x,dtype=float)
    if a.size==0:return {'max':None,'mean':None,'p95':None,'n':0}
    return {'max':float(a.max()),'mean':float(a.mean()),'p95':float(np.quantile(a,.95)),'n':a.size}


def diff(a,b):
    delta=abs(np.asarray(a)-np.asarray(b))
    return {**stat(delta),'worst_index':list(map(int,np.unravel_index(np.argmax(delta),delta.shape))) if delta.ndim else []}


def derived(p,c,targets,ball):
    selected=p[c.defender_indices]
    F=fg.calculate_local_fragility(c.individual_criticality)
    return {'p':p,'indices':c.defender_indices,'P_D':c.baseline_defensive_control,
            'C':c.individual_criticality,'removed':c.removed_defensive_control,
            'residual':c.removal_residual,'B':fg.calculate_absorbed_control(selected,c.individual_criticality),
            'R':fg.calculate_replacement_capacity(selected,c.individual_criticality),
            'F':F,'local_idx':fg.identify_critical_defenders(c.individual_criticality,c.defender_indices),
            'W':fg.calculate_worst_case_control(c.baseline_defensive_control,F)}


def summaries(arrays,targets,ball):
    c=fg.DefensiveCriticalityResult(arrays['indices'],arrays['P_D'],arrays['C'],arrays['removed'],arrays['residual'])
    weights={'uniform':fg.uniform_weights(targets),**{f'ball_{bw}m':fg.ball_proximity_weights(targets,ball,bw) for bw in (10,15,20)}}
    return {name:asdict(fg.aggregate_spatial_fragility(c,arrays['p'],w)) for name,w in weights.items()}


def evaluate(positions,velocities,ball,targets,rates,defending,keepers,model,batch=96):
    chunks=[]
    for start in range(0,len(targets),batch):
        r=pc.calculate_pitch_control(positions,velocities,ball,targets[start:start+batch],rates,model,True)
        c=fg.calculate_individual_criticality(r.cumulative_hazards,r.individual_control,defending,keepers)
        chunk=derived(r.individual_control,c,r.targets,ball)
        chunk['baseline_residual']=r.residual
        chunks.append(chunk)
        del r,c  # Release retained H before allocating the next audit batch.
    out={k:(chunks[0][k] if k=='indices' else np.concatenate([a[k] for a in chunks],axis=-1)) for k in chunks[0]}
    out['summaries']=summaries(out,targets,ball)
    return out


def summary_delta(a,b):
    rows={}
    for scheme,sa in a.items():
        sb=b[scheme];r={}
        for key in sa:
            if key=='defender_indices':continue
            x,y=np.asarray(sa[key]),np.asarray(sb[key])
            if key=='replacement_capacity':
                shared=np.isfinite(x)&np.isfinite(y)
                r[key]={'error':stat(abs(x[shared]-y[shared])),'validity_changes':int(np.count_nonzero(np.isfinite(x)!=np.isfinite(y)))}
            elif key=='critical_defender_idx':r[key]={'first':int(x),'second':int(y),'changed':bool(x!=y)}
            else:r[key]=diff(x,y)
        r['top_two_margins']=[float(np.sort(s['individual_criticality'])[-1]-np.sort(s['individual_criticality'])[-2]) for s in (sa,sb)]
        rows[scheme]=r
    return rows


def compare(a,b):
    report={k:diff(a[k],b[k]) for k in ('C','P_D','removed','p','B','F','W')}
    shared=np.isfinite(a['R'])&np.isfinite(b['R'])
    report['R']={'error':stat(abs(a['R'][shared]-b['R'][shared])),
                 'validity_changes':int(np.count_nonzero(np.isfinite(a['R'])!=np.isfinite(b['R'])))}
    meaningful=(a['F']>=1e-6)&(b['F']>=1e-6)
    switches=(a['local_idx']!=b['local_idx'])&meaningful
    report['local_identity']={'all_changes':int(np.count_nonzero(a['local_idx']!=b['local_idx'])),
                             'meaningful_changes':int(np.count_nonzero((a['local_idx']!=b['local_idx'])&meaningful)),
                             'validity_changes':int(np.count_nonzero((a['local_idx']>=0)!=(b['local_idx']>=0)))}
    for label,x in (('first',a),('second',b)):
        ordered=np.sort(x['C'],axis=0)
        report['local_identity'][label+'_top_two_margin']=stat(ordered[-1]-ordered[-2])
        report['local_identity'][label+'_switch_margin']=stat((ordered[-1]-ordered[-2])[switches])
    report['local_identity']['examples']=[{'target':int(g),'first':int(a['local_idx'][g]),'second':int(b['local_idx'][g])} for g in np.flatnonzero(switches)[:10]]
    report['summaries']=summary_delta(a['summaries'],b['summaries'])
    return report


def team_oracle(tau,tb,rates,defending,U,sigma,removed=None):
    """Independent scalar adaptive integration of each team's incidence."""
    keep=np.ones(len(tau),dtype=bool)
    if removed is not None:keep[removed]=False
    t=tau[keep];rates=rates[keep];mask=defending[keep]
    points=sorted({float(v-tb) for v in t if 0<v-tb<U})
    cache={}
    def density(u,side):
        if u not in cache:
            H=math.fsum(scalar_H(u,tj,tb,rj,sigma) for tj,rj in zip(t,rates))
            h=[scalar_h(u,tj,tb,rj,sigma) for tj,rj in zip(t,rates)]
            S=math.exp(-H)
            cache[u]=(S*math.fsum(hj for hj,m in zip(h,mask) if not m),S*math.fsum(hj for hj,m in zip(h,mask) if m))
        return cache[u][side]
    values=[];errors=[]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        for side in (0,1):
            v,e=quad(lambda u:density(u,side),0.,U,points=points,epsabs=1e-11,epsrel=1e-10,limit=250)
            values.append(v);errors.append(e)
    if caught:raise RuntimeError([str(w.message) for w in caught])
    residual=math.exp(-math.fsum(scalar_H(U,tj,tb,rj,sigma) for tj,rj in zip(t,rates)))
    if abs(sum(values)+residual-1)>1e-9:raise RuntimeError('Oracle mass failure')
    return np.array(values),residual,max(errors)


def same_grid(s,targets,model,defending,all_geometry=True):
    rates=np.full(len(s.positions),4.3)
    r=pc.calculate_pitch_control(s.positions,s.velocities,s.ball_position,targets,rates,model,True)
    saved=r.cumulative_hazards.copy();original_mask=defending.copy()
    grouped=fg.aggregate_team_hazards(r.cumulative_hazards,defending)
    grouped_p=pc.integrate_control(grouped,pc.survival_function(grouped))
    grouping=diff(grouped_p,np.stack([r.individual_control[~defending].sum(0),r.individual_control[defending].sum(0)]))
    c=fg.calculate_individual_criticality(r.cumulative_hazards,r.individual_control,defending,s.goalkeeper_mask)
    errors={'geometry':[],'sliced':[],'C':[],'residual':[],'H':[],'attacker_gain_identity':[],'absorption_identity':[]}
    for k,j in enumerate(c.defender_indices):
        keep=np.arange(len(s.positions))!=j
        gH=fg.remove_defender(r.cumulative_hazards,defending,j)
        gS=pc.survival_function(gH);gp=pc.integrate_control(gH,gS)
        ss=pc.survival_function(r.cumulative_hazards[keep]);ip=pc.integrate_control(r.cumulative_hazards[keep],ss)
        reference=np.stack([ip[~defending[keep]].sum(0),ip[defending[keep]].sum(0)])
        errors['sliced'].append(gp-reference)
        errors['residual'].append(c.removal_residual[k]-ss[:,-1])
        errors['C'].append(c.individual_criticality[k]-(r.individual_control[defending].sum(0)-reference[1]))
        absorption=(ip[defending[keep]]-r.individual_control[keep][defending[keep]]).sum(0)
        errors['absorption_identity'].append(absorption-(r.individual_control[j]-c.individual_criticality[k]))
        errors['attacker_gain_identity'].append(c.individual_criticality[k]-((reference[0]-r.individual_control[~defending].sum(0))+(ss[:,-1]-r.residual)))
        if all_geometry:
            rr=pc.calculate_pitch_control(s.positions[keep],s.velocities[keep],s.ball_position,targets,rates[keep],model,True)
            expected=np.stack([rr.individual_control[~defending[keep]].sum(0),rr.individual_control[defending[keep]].sum(0)])
            errors['geometry'].append(gp-expected)
            errors['H'].append(np.array([np.max(abs(rr.cumulative_hazards-r.cumulative_hazards[keep]))]))
        if not np.all(ip>=r.individual_control[keep]-1e-12):raise RuntimeError('Remaining incidence decreased')
        np.testing.assert_allclose(gp.sum(0)+gS[:,-1],1,atol=1e-12,rtol=0)
    np.testing.assert_array_equal(saved,r.cumulative_hazards);np.testing.assert_array_equal(original_mask,defending)
    result={k:stat(abs(np.concatenate([a.ravel() for a in v]))) for k,v in errors.items() if v}
    result['grouping']=grouping;result['candidates']=c.defender_indices.tolist()
    for k,v in result.items():
        if isinstance(v,dict) and v.get('max',0)>1e-12:result.setdefault('tolerance_failures',[]).append(k)
    return result


def flatten(value,prefix=''):
    out={}
    if isinstance(value,dict):
        for key,v in value.items():out.update(flatten(v,prefix+str(key)+'/'))
    elif hasattr(value,'__dataclass_fields__'):out.update(flatten(asdict(value),prefix))
    else:out[prefix]=np.asarray(value)
    return out


def capture(path,positions,velocities,ball,targets,rates,defending,keepers,model,phase):
    r=pc.calculate_pitch_control(positions,velocities,ball,targets,rates,model,True)
    c=fg.calculate_individual_criticality(r.cumulative_hazards,r.individual_control,defending,keepers)
    a=derived(r.individual_control,c,targets,ball);a['summaries']=summaries(a,targets,ball)
    a.update(H=r.cumulative_hazards,baseline_residual=r.residual,targets=targets,
             weights={'uniform':fg.uniform_weights(targets),**{str(bw):fg.ball_proximity_weights(targets,ball,bw) for bw in (10,15,20)}})
    packed=flatten(a)
    if phase=='before':np.savez(path,**packed);return {'captured':len(packed)}
    with np.load(path) as b:
        mismatches=[k for k in packed if not np.array_equal(b[k],packed[k],equal_nan=True)]
    return {'arrays':len(packed),'exact':not mismatches,'mismatches':mismatches}


def timing(fn,n):
    for _ in range(2):fn()
    times=[]
    for _ in range(n):
        start=perf_counter();value=fn();times.append(perf_counter()-start);del value
    return {'median':float(np.median(times)),'mean':float(np.mean(times)),'min':min(times),'max':max(times),'n':n}


def benchmarks(s,targets):
    out={};defending=s.team_ids==s.home_team_id;rates=np.full(len(s.positions),4.3)
    for dt,n in ((.05,7),(.025,7),(.01,3)):
        model=replace(pc.PitchControlModel(),integration_step=dt)
        if dt!=.01:
            make=lambda:pc.calculate_pitch_control(s.positions,s.velocities,s.ball_position,targets,rates,model,True)
            baseline=timing(make,n);r=make()
            removal=lambda:fg.calculate_individual_criticality(r.cumulative_hazards,r.individual_control,defending,s.goalkeeper_mask)
            removal_time=timing(removal,n);c=removal()
            metrics=lambda:summaries(derived(r.individual_control,c,targets,s.ball_position),targets,s.ball_position)
            derived_time=timing(metrics,n)
            def pipeline():
                b=make();cc=fg.calculate_individual_criticality(b.cumulative_hazards,b.individual_control,defending,s.goalkeeper_mask)
                return summaries(derived(b.individual_control,cc,targets,s.ball_position),targets,s.ball_position)
            end=timing(pipeline,n)
            del r,c
            out[str(dt)]={'baseline':baseline,'removals':removal_time,'derived_four_weights':derived_time,'end_to_end':end,'mode':'full grid, retained H'}
        else:
            stage=[]
            def batched_pipeline():
                a=evaluate(s.positions,s.velocities,s.ball_position,targets,rates,defending,s.goalkeeper_mask,model)
                return a
            out[str(dt)]={'end_to_end':timing(batched_pipeline,n),'mode':'full target coverage, 96-target batches, H retained per batch'}
    return out


def contract_probes():
    """Observe unsupported/invalid inputs without inventing successful contracts."""
    H=np.array([1.,2.,3.])[:,None,None]*[0.,1.]
    p=pc.integrate_control(H,pc.survival_function(H))
    d=np.array([True,True,False]);k=np.zeros(3,dtype=bool)
    def crit(**kw):
        return fg.calculate_individual_criticality(kw.get('H',H),kw.get('p',p),kw.get('d',d),kw.get('k',k))
    fixture=fg.DefensiveCriticalityResult(np.array([0,1]),np.array([.8,.6]),np.array([[.4,0.],[0.,.2]]),np.array([[.4,.6],[.8,.4]]),np.zeros((2,2)))
    supplied_p=np.array([[.5,.1],[.1,.3],[.2,.2]])
    def bad_indices(indices):
        result=replace(fixture,defender_indices=np.asarray(indices))
        return fg.aggregate_spatial_fragility(result,supplied_p,np.ones(2))
    cases={
        'remove/numeric_mask':lambda:fg.remove_defender(H,np.array([1,1,0]),0),
        'remove/scalar_mask':lambda:fg.remove_defender(H,np.array(True),0),
        'remove/wrong_mask_length':lambda:fg.remove_defender(H,np.array([True,True]),0),
        'remove/negative_index':lambda:fg.remove_defender(H,d,-1),
        'remove/attacker_index':lambda:fg.remove_defender(H,d,2),
        'remove/boolean_index':lambda:fg.remove_defender(H,d,True),
        'remove/float_index':lambda:fg.remove_defender(H,d,0.),
        'criticality/zero_candidates':lambda:crit(k=np.ones(3,dtype=bool)),
        'criticality/all_attack':lambda:crit(d=np.zeros(3,dtype=bool)),
        'criticality/all_defense':lambda:crit(d=np.ones(3,dtype=bool)),
        'criticality/numeric_keeper_mask':lambda:crit(k=np.array([0,0,1])),
        'criticality/scalar_keeper_mask':lambda:crit(k=np.array(False)),
        'criticality/mismatched_p_H':lambda:crit(p=np.zeros((3,1))),
        'criticality/nan_p':lambda:crit(p=np.full((3,1),np.nan)),
        'criticality/inf_p':lambda:crit(p=np.full((3,1),np.inf)),
        'criticality/H_rank_two':lambda:crit(H=H[:,0]),
        'criticality/H_singleton_time':lambda:crit(H=H[:,:,:1]),
        'criticality/H_empty_time':lambda:crit(H=H[:,:,:0]),
        'criticality/p_rank_one':lambda:crit(p=p[:,0]),
        'criticality/p_wrong_N':lambda:crit(p=p[:2]),
        'criticality/p_wrong_G':lambda:crit(p=np.repeat(p,2,axis=1)),
        'criticality/keeper_wrong_length':lambda:crit(k=np.zeros(2,dtype=bool)),
        'criticality/defense_wrong_rank':lambda:crit(d=d[:,None]),
        'aggregate/negative_H':lambda:fg.aggregate_team_hazards(-H,d),
        'aggregate/descending_H':lambda:fg.aggregate_team_hazards(H[:,:,::-1],d),
        'aggregate/nan_H':lambda:fg.aggregate_team_hazards(np.full_like(H,np.nan),d),
        'aggregate/zero_targets':lambda:fg.aggregate_team_hazards(H[:,:0],d),
        'aggregate/float32_H':lambda:fg.aggregate_team_hazards(H.astype(np.float32),d),
        'absorbed/broadcast':lambda:fg.calculate_absorbed_control(np.array([[.5],[.2]]),np.array([.1,.2,.3])),
        'replacement/integer_dtype':lambda:fg.calculate_replacement_capacity(np.array([1,0]),np.array([0,0])),
        'replacement/float32_dtype':lambda:fg.calculate_replacement_capacity(np.array([.1],dtype=np.float32),np.array([.02],dtype=np.float32)),
        'replacement/list_input':lambda:fg.calculate_replacement_capacity([.1],[.02]),
        'replacement/zero_cutoff':lambda:fg.calculate_replacement_capacity(np.zeros(1),np.zeros(1),0),
        'replacement/negative_cutoff':lambda:fg.calculate_replacement_capacity(np.zeros(1),np.zeros(1),-1),
        'replacement/nan_cutoff':lambda:fg.calculate_replacement_capacity(np.ones(1),np.zeros(1),np.nan),
        'replacement/inf_cutoff':lambda:fg.calculate_replacement_capacity(np.ones(1),np.zeros(1),np.inf),
        'replacement/negative_C':lambda:fg.calculate_replacement_capacity(np.array([.1]),np.array([-.01])),
        'replacement/C_above_p':lambda:fg.calculate_replacement_capacity(np.array([.1]),np.array([.2])),
        'replacement/tiny_negative_C':lambda:fg.calculate_replacement_capacity(np.array([1e-6]),np.array([-1e-13]),1e-6),
        'identity/unsigned_indices':lambda:fg.identify_critical_defenders(np.zeros((1,2)),np.array([7],dtype=np.uint64)),
        'identity/duplicate_indices':lambda:fg.identify_critical_defenders(np.ones((2,2)),np.array([7,7])),
        'identity/zero_candidates':lambda:fg.identify_critical_defenders(np.zeros((0,2)),np.array([],dtype=int)),
        'identity/nan_threshold':lambda:fg.identify_critical_defenders(np.ones((1,2)),np.array([7]),np.nan),
        'identity/negative_threshold':lambda:fg.identify_critical_defenders(np.zeros((1,2)),np.array([7]),-1.),
        'spatial/negative_indices':lambda:bad_indices([-1,1]),
        'spatial/duplicate_indices':lambda:bad_indices([0,0]),
        'spatial/out_of_range_indices':lambda:bad_indices([0,3]),
        'spatial/negative_weights':lambda:fg.spatial_average(np.array([.2,.8]),np.array([2.,-1.])),
        'spatial/nan_weights':lambda:fg.spatial_average(np.array([.2,.8]),np.array([np.nan,1.])),
        'spatial/inf_weights':lambda:fg.spatial_average(np.array([.2,.8]),np.array([np.inf,1.])),
        'spatial/zero_weights':lambda:fg.spatial_average(np.array([.2,.8]),np.zeros(2)),
        'spatial/wrong_weight_length':lambda:fg.spatial_average(np.array([.2,.8]),np.ones(3)),
        'spatial/nonfinite_surface':lambda:fg.spatial_average(np.array([np.nan,.8]),np.ones(2)),
        'weights/zero_bandwidth':lambda:fg.ball_proximity_weights(np.array([[0.,0.],[15.,0.]]),np.zeros(2),0.),
        'weights/negative_bandwidth':lambda:fg.ball_proximity_weights(np.array([[0.,0.],[15.,0.]]),np.zeros(2),-15.),
        'weights/nan_bandwidth':lambda:fg.ball_proximity_weights(np.array([[0.,0.],[15.,0.]]),np.zeros(2),np.nan),
        'weights/bool_bandwidth':lambda:fg.ball_proximity_weights(np.array([[0.,0.],[15.,0.]]),np.zeros(2),True),
        'weights/empty_targets':lambda:fg.ball_proximity_weights(np.zeros((0,2)),np.zeros(2)),
        'weights/wrong_ball_shape':lambda:fg.ball_proximity_weights(np.zeros((3,2)),np.zeros((2,3))),
        'weights/extra_target_column':lambda:fg.ball_proximity_weights(np.zeros((3,3)),np.zeros(2)),
        'weights/all_underflow':lambda:fg.ball_proximity_weights(np.array([[10000.,10000.]]),np.zeros(2),1.),
        'weights/finite_overflow':lambda:fg.ball_proximity_weights(np.array([[1e308,0.]]),np.zeros(2)),
        'weights/int16_overflow':lambda:fg.ball_proximity_weights(np.array([[200,0]],dtype=np.int16),np.array([-200,0],dtype=np.int16),100.),
    }
    report={}
    valid_cases={'aggregate/float32_H','replacement/float32_dtype','replacement/integer_dtype',
                 'replacement/list_input','replacement/tiny_negative_C',
                 'weights/all_underflow','weights/int16_overflow'}
    for name,fn in cases.items():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('error')
            try:
                value=fn()
                if name not in valid_cases:
                    raise AssertionError(f'{name}: invalid input was accepted')
                if name=='weights/int16_overflow':
                    np.testing.assert_allclose(value,[math.exp(-8)],atol=1e-15,rtol=0)
                if name=='weights/all_underflow':np.testing.assert_array_equal(value,[0.])
                if name in valid_cases-{'weights/all_underflow'} and np.asarray(value).dtype!=np.float64:
                    raise AssertionError(f'{name}: expected Float64 promotion')
                if hasattr(value,'__dataclass_fields__'):description={key:{'shape':list(np.asarray(v).shape),'value':np.asarray(v).tolist()} for key,v in asdict(value).items()}
                else:description={'value':np.asarray(value).tolist(),'shape':list(np.asarray(value).shape),'dtype':str(np.asarray(value).dtype)}
                report[name]={'passed':True,'valid_input':True,'returned':description}
            except (TypeError,ValueError,IndexError,FloatingPointError) as exc:
                if name in valid_cases:raise AssertionError(f'{name}: valid input rejected') from exc
                report[name]={'passed':True,'valid_input':False,'error':type(exc).__name__,'message':str(exc)}
            report[name]['warnings']=[str(w.message) for w in caught]
    return report


def performance_worker(output,step):
    """Fresh-process stage timings and Windows working-set high-water mark."""
    from src.data.snapshots import load_snapshot
    load=lambda:load_snapshot(1874553,2,29152)
    loading=timing(load,5);s=load();targets=pc.init_grid(s.pitch_length,s.pitch_width,2.5).targets
    rates=np.full(22,4.3);defending=s.team_ids==s.home_team_id
    model=replace(pc.PitchControlModel(),integration_step=step)
    batch=96 if step==.01 else len(targets)
    def pipeline():
        stages={'baseline':0.,'removals':0.,'derived':0.};chunks=[];start=perf_counter()
        for first in range(0,len(targets),batch):
            tick=perf_counter();r=pc.calculate_pitch_control(s.positions,s.velocities,s.ball_position,targets[first:first+batch],rates,model,True)
            stages['baseline']+=perf_counter()-tick
            tick=perf_counter();c=fg.calculate_individual_criticality(r.cumulative_hazards,r.individual_control,defending,s.goalkeeper_mask)
            stages['removals']+=perf_counter()-tick
            tick=perf_counter();chunks.append(derived(r.individual_control,c,r.targets,s.ball_position));stages['derived']+=perf_counter()-tick
            del r,c
        tick=perf_counter()
        a={k:(chunks[0][k] if k=='indices' else np.concatenate([v[k] for v in chunks],axis=-1)) for k in chunks[0]}
        summaries(a,targets,s.ball_position)
        stages['derived']+=perf_counter()-tick;stages['end_to_end']=perf_counter()-start
        return stages
    for _ in range(2):pipeline()
    n=3 if step==.01 else 7;records=[pipeline() for _ in range(n)]
    result={'step':step,'horizon':10,'N':22,'M':10,'G':len(targets),'batch':batch,'n':n,'loading':loading,'ordinary_imports':True,
            'stages':{k:{'median':float(np.median([v[k] for v in records])),'mean':float(np.mean([v[k] for v in records])),
                         'min':min(v[k] for v in records),'max':max(v[k] for v in records)} for k in records[0]}}
    try:
        import ctypes
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)]+[(name,ctypes.c_size_t) for name in
                 ('PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage',
                  'QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage','PrivateUsage')]
        current=ctypes.windll.kernel32.GetCurrentProcess;current.restype=wintypes.HANDLE
        get=ctypes.windll.psapi.GetProcessMemoryInfo;get.argtypes=[wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD]
        counter=Counters();counter.cb=ctypes.sizeof(counter)
        if not get(current(),ctypes.byref(counter),counter.cb):raise OSError(ctypes.get_last_error())
        result['memory']={'peak_working_set':counter.PeakWorkingSetSize,'working_set':counter.WorkingSetSize,'private_usage':counter.PrivateUsage,
                          'scope':'whole fresh process, including imports, snapshot I/O, warmups and repeated pipeline calls'}
    except (AttributeError,OSError) as exc:result['memory']={'unavailable':repr(exc)}
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    (output/f'performance_{step}.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)


def readiness_smoke(output):
    """Two bounded real cases and one previous worst-C oracle, no adapter."""
    from src.data.snapshots import load_snapshot
    report={'ordinary_imports':True,'step':.01,'horizon':10.,'batch':96,'snapshots':[]}
    model=replace(pc.PitchControlModel(),integration_step=.01)
    for key,orientation in (((1874553,2,29152),'home'),((1996436,2,59085),'away')):
        s=load_snapshot(*key);targets=pc.init_grid(s.pitch_length,s.pitch_width,2.5).targets
        defending=s.team_ids==(s.home_team_id if orientation=='home' else s.away_team_id)
        rates=np.full(len(s.positions),4.3)
        saved=[v.copy() for v in (s.positions,s.velocities,s.ball_position,defending,s.goalkeeper_mask)]
        a=evaluate(s.positions,s.velocities,s.ball_position,targets,rates,defending,s.goalkeeper_mask,model,96)
        np.testing.assert_allclose(a['p'].sum(0)+a['baseline_residual'],1,atol=1e-12,rtol=0)
        np.testing.assert_allclose(a['C']+a['B'],a['p'][a['indices']],atol=1e-12,rtol=0)
        np.testing.assert_allclose(a['W']+a['F'],a['P_D'],atol=1e-12,rtol=0)
        np.testing.assert_allclose(a['W'],a['removed'].min(0),atol=1e-12,rtol=0)
        chosen=np.unique(np.r_[np.linspace(0,len(targets)-1,24,dtype=int),[555,632]])
        equivalence=same_grid(s,targets[chosen],model,defending)
        if equivalence.get('tolerance_failures'):raise AssertionError(equivalence)
        limited=targets[chosen[:12]]
        split=evaluate(s.positions,s.velocities,s.ball_position,limited,rates,defending,s.goalkeeper_mask,model,3)
        unsplit=evaluate(s.positions,s.velocities,s.ball_position,limited,rates,defending,s.goalkeeper_mask,model,12)
        for name in split:
            if name!='summaries':np.testing.assert_array_equal(split[name],unsplit[name])
        for weighting,values in split['summaries'].items():
            for name,value in values.items():np.testing.assert_array_equal(value,unsplit['summaries'][weighting][name])
        for value,old in zip((s.positions,s.velocities,s.ball_position,defending,s.goalkeeper_mask),saved):np.testing.assert_array_equal(value,old)
        report['snapshots'].append({'key':list(key),'defense':orientation,'dimensions':[s.pitch_length,s.pitch_width],
             'targets':len(targets),'candidates':a['indices'].tolist(),'detected':int(s.detected_mask.sum()),
             'residual':stat(a['residual']),'baseline_residual':stat(a['baseline_residual']),
             'baseline_mass_error':stat(abs(a['p'].sum(0)+a['baseline_residual']-1)),
             'residual_reevaluation_flag':bool(a['residual'].max()>1e-6),'same_grid':equivalence,
             'reference_targets':chosen.tolist(),'split_unsplit_exact':True,'unchanged_inputs':True,
             'uniform':a['summaries']['uniform'],'ball_15m':a['summaries']['ball_15m']})
    s=load_snapshot(1986691,1,26413);target=pc.init_grid(s.pitch_length,s.pitch_width,2.5).targets[790]
    defending=s.team_ids==s.away_team_id;rates=np.full(22,4.3)
    tau=np.array([.7+math.hypot(*(target-(x+.7*v)))/5 for x,v in zip(s.positions,s.velocities)])
    tb=math.hypot(*(target-s.ball_position))/15
    base,base_res,err=team_oracle(tau,tb,rates,defending,10.,.45)
    reduced,res,err2=team_oracle(tau,tb,rates,defending,10.,.45,18)
    actual=evaluate(s.positions,s.velocities,s.ball_position,target[None,:],rates,defending,s.goalkeeper_mask,model)
    row=int(np.flatnonzero(actual['indices']==18)[0]);reference=float(base[1]-reduced[1]);error=abs(actual['C'][row,0]-reference)
    if error>1e-4:raise AssertionError(f'worst-C case exceeds preferred tolerance: {error}')
    report['previous_worst_oracle']={'key':[1986691,1,26413],'target':790,'coordinates':target.tolist(),
            'defender_row':18,'C':float(actual['C'][row,0]),'quad_C':reference,'error':float(error),'quad_error':max(err,err2)}
    def convert(value):
        if isinstance(value,np.ndarray):return value.tolist()
        if isinstance(value,np.generic):return value.item()
        raise TypeError(type(value).__name__)
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    (output/'readiness_smoke.json').write_text(json.dumps(report,indent=2,default=convert))
    print('Readiness smoke passed for both full grids and the prior worst-C oracle',flush=True)


def run(output,phase):
    from src.data.snapshots import load_snapshot
    import polars as pl
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    report={'phase':phase,'ordinary_imports':True,'snapshots':[],'quad_epsabs':1e-11,'quad_epsrel':1e-10,'seed':20261215,
            'contract_probes':contract_probes()}
    selection=output/'selection.json'
    if selection.exists():selected=json.loads(selection.read_text())
    else:
        selected=[{'key':[1874553,1,15776],'defense':'away'},{'key':[1874553,2,29152],'defense':'home'},
                  {'key':[1996436,2,59085],'defense':'home'}]
        for mid,period,order,defense in ((1927964,1,'low','away'),(1959846,2,'high','home'),(1986691,1,'high','away')):
            frames=pl.scan_parquet(ROOT/f'data/processed/frames/{mid}.parquet').filter(pl.col('valid_snapshot')&(pl.col('period')==period)).select('frame','n_detected_players').sort(['n_detected_players','frame']).collect()
            row=frames.row(0 if order=='low' else -1,named=True)
            selected.append({'key':[mid,period,row['frame']],'defense':defense})
        selection.write_text(json.dumps(selected,indent=2))
    # Two synthetic capture cases use different N/G and include keeper/zero-rate behavior.
    report['synthetic_regression']=[]
    for i in range(2):
        rng=np.random.default_rng(20261215+i);N,G=((5,7),(4,3))[i]
        x=rng.normal(size=(N,2))*5;v=rng.normal(size=(N,2));t=rng.normal(size=(G,2))*4
        d=np.arange(N)%2==0;k=np.zeros(N,dtype=bool);k[0]=True;rates=np.linspace(0.,6.,N)
        report['synthetic_regression'].append(capture(output/f'synthetic_{i}.npz',x,v,np.array([1.,2.]),t,rates,d,k,pc.PitchControlModel(),phase))
    for number,choice in enumerate(selected):
        key=choice['key'];s=load_snapshot(*key)
        defending=s.team_ids==(s.home_team_id if choice['defense']=='home' else s.away_team_id)
        grid=pc.init_grid(s.pitch_length,s.pitch_width,2.5);targets=grid.targets;rates=np.full(22,4.3)
        saved=[a.copy() for a in (s.positions,s.velocities,s.ball_position)]
        row={'key':key,'defense':choice['defense'],'team_id':int(s.team_ids[defending][0]),'dimensions':[s.pitch_length,s.pitch_width],
             'grid':list(grid.shape),'detected':int(s.detected_mask.sum()),'extrapolated':int(s.extrapolated_mask.sum()),
             'unknown':int(s.unknown_detection_mask.sum()),'ball':s.ball_position.tolist(),'ball_detected':s.ball_is_detected,
             'direction':s.home_attacking_direction,'candidates':np.flatnonzero(defending&~s.goalkeeper_mask).tolist(),
             'player_ids':s.player_ids.tolist(),'shirt_numbers':s.shirt_numbers.tolist()}
        if number<2:row['regression']=capture(output/f'real_{number}.npz',s.positions,s.velocities,s.ball_position,targets,rates,defending,s.goalkeeper_mask,pc.PitchControlModel(),phase)
        evaluations={}
        for dt in (.05,.025,.01):
            a=evaluate(s.positions,s.velocities,s.ball_position,targets,rates,defending,s.goalkeeper_mask,replace(pc.PitchControlModel(),integration_step=dt))
            evaluations[dt]=a
            candidate_p=a['p'][a['indices']]
            np.testing.assert_allclose(a['C']+a['removed'],np.broadcast_to(a['P_D'],a['C'].shape),atol=1e-12,rtol=0)
            if a['C'].min()<-1e-12 or np.max(a['C']-candidate_p)>1e-12:raise RuntimeError('Criticality bounds')
            row[str(dt)]={'C':stat(a['C']),'C_min':float(a['C'].min()),'removal_residual':stat(a['residual']),
                          'baseline_mass_error':stat(abs(a['p'].sum(0)+a['baseline_residual']-1)),
                          'baseline_residual':stat(a['baseline_residual']),'summaries':a['summaries']}
        row['convergence']={f'{a}-{b}':compare(evaluations[a],evaluations[b]) for a,b in ((.05,.025),(.025,.01),(.05,.01))}
        # Direct recomputation for every candidate/full familiar grid; bounded targets elsewhere.
        reference_indices=np.arange(len(targets)) if number==1 else np.unique(np.linspace(0,len(targets)-1,24,dtype=int))
        row['same_grid']={'target_count':len(reference_indices),**same_grid(s,targets[reference_indices],pc.PitchControlModel(),defending)}
        print('same-grid/convergence',key,flush=True)
        a=evaluations[.05];fine=evaluations[.01]
        distance=np.linalg.norm(s.positions[:,None,:]-targets[None,:,:],axis=-1).min(0)
        rules={'contested':int(np.argmin(abs(a['P_D']-.5))),'high_C':int(np.argmax(a['F'])),
               'low_C':int(np.argmin(a['F'])),'ball_near':int(np.argmin(np.linalg.norm(targets-s.ball_position,axis=1))),
               'isolated':int(np.argmax(distance)),'step_stress':int(np.argmax(abs(a['C']-fine['C']).max(0)))}
        if number==2:rules.update(prior_555=555,prior_632=632)
        if number>=3:rules={k:v for k,v in rules.items() if k in ('high_C','ball_near','step_stress')}
        row['oracle']=[]
        for g in sorted(set(rules.values())):
            target=targets[g];tau=np.array([.7+math.hypot(*(target-(x+.7*v)))/5 for x,v in zip(s.positions,s.velocities)])
            tb=math.hypot(*(target-s.ball_position))/15
            baseline,res,err=team_oracle(tau,tb,rates,defending,10.,.45)
            js=a['indices'] if number<3 else a['indices'][np.unique([np.argmax(a['C'][:,g]),np.argmax(a['B'][:,g]),np.argmin(a['p'][a['indices'],g])])]
            q,qr,qerr=oracle(tau,tb,rates,.45,10.) if g==rules['high_C'] else (None,None,0.)
            if q is not None:np.testing.assert_allclose(baseline,[q[~defending].sum(),q[defending].sum()],atol=1e-10,rtol=0)
            entry={'target_index':g,'coordinates':target.tolist(),'labels':[k for k,v in rules.items() if v==g],
                   'tau':tau.tolist(),'Tb':tb,'baseline':baseline.tolist(),'residual':res,'quad_error':max(err,qerr),'candidates':[]}
            superfine=evaluate(s.positions,s.velocities,s.ball_position,target[None,:],rates,defending,s.goalkeeper_mask,replace(pc.PitchControlModel(),integration_step=.005))
            for j in js:
                cr=int(np.flatnonzero(a['indices']==j)[0]);removed,rr,re=team_oracle(tau,tb,rates,defending,10.,.45,int(j))
                C=baseline[1]-removed[1]
                if q is not None:p=float(q[j])
                else:
                    def density(u):return math.exp(-math.fsum(scalar_H(u,t,tb,r,.45) for t,r in zip(tau,rates)))*scalar_h(u,tau[j],tb,rates[j],.45)
                    p,pe=quad(density,0,10,epsabs=1e-11,epsrel=1e-10,points=sorted({float(t-tb) for t in tau if 0<t-tb<10}),limit=250)
                    re=max(re,pe)
                R=(p-C)/p if p>=.01 else float('nan')
                candidate={'row':int(j),'player_id':int(s.player_ids[j]),'C':float(C),'p':p,'R':R,'removed':removed.tolist(),'residual':rr,'quad_error':re}
                for dt,value in evaluations.items():
                    candidate[str(dt)]={'C':float(value['C'][cr,g]),'C_error':float(abs(value['C'][cr,g]-C)),
                                        'P_D_error':float(abs(value['P_D'][g]-baseline[1])),
                                        'removed_error':float(abs(value['removed'][cr,g]-removed[1])),
                                        'R':float(value['R'][cr,g]),'R_error':float(abs(value['R'][cr,g]-R))}
                candidate['0.005']={}
                # Selected-target refinement, never a full-pitch .005 tensor.
                candidate['0.005']={'C':float(superfine['C'][cr,0]),'C_error':float(abs(superfine['C'][cr,0]-C))}
                entry['candidates'].append(candidate)
            row['oracle'].append(entry)
        print('quadrature',key,flush=True)
        if number<2:
            fifteen=evaluate(s.positions,s.velocities,s.ball_position,targets,rates,defending,s.goalkeeper_mask,replace(pc.PitchControlModel(),integration_horizon=15,integration_step=.025))
            row['horizon_10_15']=compare(evaluations[.025],fifteen)
            row['horizon_15_residual']=stat(fifteen['residual'])
        # Paired-coordinate and target permutation tests on a bounded exact selection.
        ids=np.unique(list(rules.values()));chosen=targets[ids]
        normal=evaluate(s.positions,s.velocities,s.ball_position,chosen,rates,defending,s.goalkeeper_mask,pc.PitchControlModel())
        rotated=evaluate(-s.positions,-s.velocities,-s.ball_position,-chosen,rates,defending,s.goalkeeper_mask,pc.PitchControlModel())
        row['rotation']={k:bool(np.array_equal(normal[k],rotated[k],equal_nan=True)) for k in ('p','C','P_D','R','local_idx','W')}
        for v,b in zip((s.positions,s.velocities,s.ball_position),saved):np.testing.assert_array_equal(v,b)
        if number==1:row['benchmark']=benchmarks(s,targets)
        report['snapshots'].append(row)
        def json_value(v):
            if isinstance(v,np.ndarray):return v.tolist()
            if isinstance(v,np.generic):return v.item()
            raise TypeError(type(v).__name__)
        (output/f'{phase}.json').write_text(json.dumps(report,indent=2,default=json_value))
        print('completed',phase,key,flush=True)
    print('report',output/f'{phase}.json',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--phase',choices=('before','after'))
    parser.add_argument('--performance-step',type=float,choices=(.05,.025,.01))
    parser.add_argument('--readiness-smoke',action='store_true')
    args=parser.parse_args()
    if args.readiness_smoke:readiness_smoke(args.output)
    elif args.performance_step is not None:performance_worker(args.output,args.performance_step)
    elif args.phase is not None:run(args.output,args.phase)
    else:parser.error('provide --phase, --performance-step or --readiness-smoke')
