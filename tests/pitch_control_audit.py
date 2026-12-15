"""Optional bounded local-data/reference audit, independent of unit fixtures.

From the project root:
    python -B tests/pitch_control_audit.py <temporary-directory> before
    python -B tests/pitch_control_audit.py <same-directory> after

The first invocation stores valid-output baselines for the code then present;
the second compares against those files. Reports/real arrays stay in scratch,
never in unit fixtures. No plotting, data writes or full-inventory model scan.
"""
import contextlib
from dataclasses import replace
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import platform
import sys
from time import perf_counter
import warnings

import numpy as np
from scipy.integrate import quad, solve_ivp

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
from src.models import pitch_control as pc


def scalar_h(u, tau, tb, rate, sigma):
    x = math.pi / (math.sqrt(3) * sigma) * (tb + u - tau)
    f = 1 / (1 + math.exp(-x)) if x >= 0 else math.exp(x) / (1 + math.exp(x))
    return rate * f


def scalar_H(u, tau, tb, rate, sigma):
    a = math.pi / (math.sqrt(3) * sigma)
    b = a * (tb - tau)
    sp = lambda x: max(0., x) + math.log1p(math.exp(-abs(x)))
    return rate / a * (sp(b + a * u) - sp(b))


def oracle(tau, tb, rates, sigma, horizon):
    """Scalar quad independent of every production numerical helper."""
    transitions = sorted({float(t - tb) for t in tau if 0 < t - tb < horizon})
    values, errors = [], []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        for t, rate in zip(tau, rates):
            def density(u):
                total = math.fsum(scalar_H(u, tj, tb, rj, sigma) for tj, rj in zip(tau, rates))
                return math.exp(-total) * scalar_h(u, t, tb, rate, sigma)
            val, err = quad(density, 0., horizon, epsabs=1e-11, epsrel=1e-10, points=transitions, limit=200)
            values.append(val)
            errors.append(err)
    if caught:
        raise RuntimeError([str(w.message) for w in caught])
    residual = math.exp(-math.fsum(scalar_H(horizon, t, tb, r, sigma) for t, r in zip(tau, rates)))
    return np.array(values), residual, max(errors)


def stats(x):
    x = np.asarray(x)
    return dict(max=float(x.max()), mean=float(x.mean()), p95=float(np.quantile(x, .95)))


def compare(p, q, home):
    e = np.abs(p-q)
    return dict(individual=stats(e), home=stats(np.abs(p[home].sum(0)-q[home].sum(0))),
                away=stats(np.abs(p[~home].sum(0)-q[~home].sum(0))),
                worst_player_target=[int(x) for x in np.unravel_index(np.argmax(e), e.shape)],
                worst_home_target=int(np.argmax(abs(p[home].sum(0)-q[home].sum(0)))),
                worst_away_target=int(np.argmax(abs(p[~home].sum(0)-q[~home].sum(0)))))


def benchmark(s, targets):
    rates = np.full(len(s.positions), 4.3)
    args = (s.positions, s.velocities, s.ball_position, targets, rates, pc.PitchControlModel())
    out = {}
    for retain in (False, True):
        for _ in range(2):
            pc.calculate_pitch_control(*args, store_cumulative_hazards=retain)
        times = []
        for _ in range(12):
            start = perf_counter()
            result = pc.calculate_pitch_control(*args, store_cumulative_hazards=retain)
            times.append(1000*(perf_counter()-start))
            del result
        out[str(retain)] = dict(mean_ms=float(np.mean(times)), median_ms=float(np.median(times)),
                                min_ms=float(min(times)), p95_ms=float(np.quantile(times,.95)), n=len(times))
    return out


def synthetic():
    cases = [([.7,1.4],[4.3,4.3],0.,.45,10.),
             ([1.,1.001,1.4],[2.,7.,.5],.6,.45,3.),
             ([.7,.9,1.2,1.5],[4.3]*4,4.,.45,2.),
             ([4.,8.],[4.3,.2],0.,.45,5.),
             ([8.,12.],[.3,4.3],.2,.9,5.),
             ([.7,.73,1.],[4.3,8.6,2.],0.,.02,3.)]
    out = []
    for tau, rates, tb, sigma, U in cases:
        tau, rates = np.array(tau), np.array(rates)
        ref, residual, err = oracle(tau,tb,rates,sigma,U)
        row = dict(tau=tau.tolist(), rates=rates.tolist(), tb=tb, sigma=sigma, horizon=U,
                   quad_p=ref.tolist(), residual=residual, quad_error=err, quad_mass_error=abs(ref.sum()+residual-1))
        for step in (.1,.05,.025,.01):
            u = pc.init_time_grid(U,step)
            H = pc.cumulative_hazards(tau[:,None], np.array([tb]),u,rates,sigma)
            p = pc.integrate_control(H,pc.survival_function(H))[:,0]
            row[str(step)] = dict(error=stats(abs(p-ref)), p=p.tolist())
        u = pc.init_time_grid(U,.0005)
        h = pc.cause_specific_hazards(pc.prob_arrival(tau[:,None],np.array([tb]),u,sigma),rates)
        H = pc.cumulative_hazards(tau[:,None],np.array([tb]),u,rates,sigma)
        trap = pc.integrate_control_trapezoidal(h,pc.survival_function(H),u)[:,0]
        row['trapezoid_0.0005'] = stats(abs(trap-ref))
        # Original coupled incidence ODE, not the analytical integrated hazard.
        def rhs(u,p):
            return (1-p.sum())*np.array([scalar_h(u,t,tb,r,sigma) for t,r in zip(tau,rates)])
        sol = solve_ivp(rhs,(0.,U),np.zeros(len(tau)),method='DOP853',rtol=1e-10,atol=1e-12)
        if not sol.success:
            raise RuntimeError(sol.message)
        row['ode_error'] = stats(abs(sol.y[:,-1]-ref))
        out.append(row)
    return out


def reference_checks(geometries):
    path=ROOT/'Metrica_PitchControl.py'
    if not path.exists():
        return {'blocker':'local Shaw reference missing'}
    spec=importlib.util.spec_from_file_location('shaw_audit',path)
    ref=importlib.util.module_from_spec(spec); spec.loader.exec_module(ref)
    rows=[]
    for pos,vel,ball,target,home in geometries:
        tau=.7+np.sqrt(np.sum((target-(pos+.7*vel))**2,axis=1))/5
        tb=float(np.linalg.norm(target-ball)/15)
        q,r,err=oracle(tau,tb,np.full(len(tau),4.3),.45,10.)
        row={'target':target.tolist(),'oracle_home':float(q[home].sum()),'residual':r}
        for step in (.01,.002,.0005):
            pars=ref.default_model_params()
            pars.update(int_dt=step,max_int_time=10.,model_converge_tol=0.,time_to_control_att=float('inf'),
                        time_to_control_def=float('inf'),lambda_gk=4.3)
            players=[]
            for i in range(len(pos)):
                # Supply complete finite geometry directly; no reference missing-velocity repair.
                p=object.__new__(ref.player)
                p.position=pos[i];p.velocity=vel[i];p.vmax=5.;p.reaction_time=.7;p.tti_sigma=.45
                p.lambda_att=p.lambda_def=4.3;p.PPCF=0.
                players.append(p)
            sampled=[]
            probability=players[0].probability_intercept_ball
            def recorded(T):
                sampled.append(float(T))
                return probability(T)
            players[0].probability_intercept_ball=recorded
            with contextlib.redirect_stdout(io.StringIO()):
                ah,ad=ref.calculate_pitch_control_at_target(target,[p for p,m in zip(players,home) if m],
                                                          [p for p,m in zip(players,home) if not m],ball,pars)
            row[str(step)]={'home_error':abs(ah-q[home].sum()),'away_error':abs(ad-q[~home].sum()),
                            'residual_error':abs(1-ah-ad-r),
                            'player_error':stats(abs(np.array([p.PPCF for p in players])-q)),
                            'updates':len(sampled),'last_sample_u':sampled[-1]-tb,
                            'effective_elapsed_time':len(sampled)*step,'returned_residual':1-ah-ad}
            np.testing.assert_allclose([p.time_to_intercept for p in players],tau,atol=1e-14,rtol=1e-14)
            times=np.array([tb,tb+.3,tb+1.])
            expected=pc.prob_arrival(tau[:,None],np.array([tb]),times-tb,.45)[:,0,:]
            actual=np.array([[p.probability_intercept_ball(t) for t in times] for p in players])
            np.testing.assert_allclose(actual,expected,atol=1e-14,rtol=1e-14)
            row['movement_max_abs']=float(abs(np.array([p.time_to_intercept for p in players])-tau).max())
            row['cdf_max_abs']=float(abs(actual-expected).max())
        rows.append(row)
    return {'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'comparisons':rows}


def run(directory, phase):
    from src.data.snapshots import load_snapshot
    import polars as pl
    d=Path(directory); d.mkdir(exist_ok=True)
    out={'phase':phase,'synthetic':synthetic(),'snapshots':[]}
    selection=d/'selection.json'
    if selection.exists():
        keys=json.loads(selection.read_text())
    else:
        keys=[[1874553,1,15776],[1874553,2,29152]]
        for match in (1927964,1959846,1986691,1996436):
            frame=(pl.scan_parquet(ROOT/f'data/processed/frames/{match}.parquet')
                   .filter(pl.col('valid_snapshot')).select('period','frame','n_detected_players','ball_x','ball_y')
                   .sort(['n_detected_players','period','frame']).collect())
            # Lowest/earliest and highest/latest detected-count extremes, chosen before accuracy.
            for idx in (0,frame.height-1):
                v=frame.row(idx,named=True);keys.append([match,v['period'],v['frame']])
        selection.write_text(json.dumps(keys))
    geometries=[(np.array([[0.,0.],[6.,2.],[-3.,1.]]),np.zeros((3,2)),np.zeros(2),np.array([1.,1.]),np.array([True,False,False]))]
    for index,key in enumerate(keys):
        s=load_snapshot(*key); model=pc.PitchControlModel()
        grid=pc.init_grid(s.pitch_length,s.pitch_width,model.gridpoint_spacing)
        rates=np.full(len(s.positions),4.3);home=s.team_ids==s.home_team_id
        args=(s.positions,s.velocities,s.ball_position,grid.targets,rates)
        r=pc.calculate_pitch_control(*args,model,store_cumulative_hazards=True)
        H=r.cumulative_hazards; S=pc.survival_function(H)
        assert r.individual_control.shape==(22,len(grid.targets))
        assert r.individual_control.dtype==np.float64 and np.isfinite(r.individual_control).all()
        assert r.individual_control.min()>=0 and r.individual_control.max()<=1+1e-12
        assert r.residual.shape==(len(grid.targets),) and np.isfinite(r.residual).all()
        assert r.residual.min()>=0 and r.residual.max()<=1
        np.testing.assert_allclose(r.individual_control.sum(0)+r.residual,1.,atol=1e-12,rtol=0)
        assert H.shape==(22,len(grid.targets),201) and H.dtype==np.float64
        assert np.isfinite(H).all() and H.min()>=0 and np.diff(H,axis=-1).min()>=0
        assert not H[:,:,0].any() and np.all(S[:,0]==1.) and np.diff(S,axis=-1).max()<=0
        assert r.residual.base is None
        row={'key':key,'detected':int(s.detected_mask.sum()),'extrapolated':int(s.extrapolated_mask.sum()),
             'unknown':int(s.unknown_detection_mask.sum()),'direction':s.home_attacking_direction,
             'ball':s.ball_position.tolist(),'ball_detected':s.ball_is_detected,
             'dimensions':[s.pitch_length,s.pitch_width],'grid':list(grid.shape),'H_bytes':H.nbytes,
             'conservation':stats(abs(r.individual_control.sum(0)+r.residual-1)),
             'residual':{**stats(r.residual),'median':float(np.median(r.residual)),'above_1e-6':int((r.residual>1e-6).sum())},
             'home_range':[float(r.individual_control[home].sum(0).min()),float(r.individual_control[home].sum(0).max())]}
        if index<2:
            file=d/f'baseline_{index}.npz'
            if phase=='before':
                np.savez(file,p=r.individual_control,residual=r.residual,targets=r.targets,H=H)
            else:
                with np.load(file) as b:
                    row['regression_exact']={k:bool(np.array_equal(b[k],v)) for k,v in
                                             [('p',r.individual_control),('residual',r.residual),('targets',r.targets),('H',H)]}
            if index==1:
                row['benchmark']=benchmark(s,grid.targets)
        base=r.individual_control.copy(); base_res=r.residual.copy()
        del r,H,S
        for dt in ((.1,.025,.01) if index<2 else (.025,)):
            # Fixed batches keep fine full-grid comparison bounded in memory.
            p=np.concatenate([pc.calculate_pitch_control(s.positions,s.velocities,s.ball_position,
                 grid.targets[start:start+128],rates,replace(model,integration_step=dt)).individual_control
                 for start in range(0,len(grid.targets),128)],axis=1)
            row[f'dt_{dt}']=compare(base,p,home)
        if index<2:
            team=base[home].sum(0);distance=np.linalg.norm(grid.targets-s.ball_position,axis=1)
            nearest=np.min(np.linalg.norm(s.positions[:,None,:]-grid.targets[None,:,:],axis=2),axis=0)
            labels=['contested','dominated','ball_near','far_isolated','touchline','crowded',
                    'step_worst_individual','step_worst_home']
            local=np.sum(np.linalg.norm(s.positions[:,None,:]-grid.targets[None,:,:],axis=2)<10.,axis=0)
            indices=[int(np.argmin(abs(team-.5))),int(np.argmax(abs(team-.5))),int(np.argmin(distance)),
                     int(np.argmax(nearest)),int(np.argmax(abs(grid.targets[:,1]))),int(np.argmax(local)),
                     row['dt_0.01']['worst_player_target'][1],row['dt_0.01']['worst_home_target']]
            row['oracle']=[]
            for label,g in zip(labels,indices):
                target=grid.targets[g]
                tau=.7+np.sqrt(np.sum((target-(s.positions+.7*s.velocities))**2,axis=1))/5
                tb=float(np.sqrt(np.sum((target-s.ball_position)**2))/15)
                q,res,err=oracle(tau,tb,rates,.45,10.)
                o={'label':label,'index':g,'target':target.tolist(),'tau':tau.tolist(),'tb':tb,
                   'quad_error':err,'quad_mass_error':abs(q.sum()+res-1),
                   'default_error':compare(base[:,g:g+1],q[:,None],home)}
                for dt in (.025,.01):
                    f=pc.calculate_pitch_control(s.positions,s.velocities,s.ball_position,target[None,:],rates,replace(model,integration_step=dt))
                    o[str(dt)]=compare(f.individual_control,q[:,None],home)
                u=pc.init_time_grid(10.,.0005)
                h=pc.cause_specific_hazards(pc.prob_arrival(tau[:,None],np.array([tb]),u,.45),rates)
                H=pc.cumulative_hazards(tau[:,None],np.array([tb]),u,rates,.45)
                trap=pc.integrate_control_trapezoidal(h,pc.survival_function(H),u)
                o['trap_0.0005']=compare(trap,q[:,None],home)
                row['oracle'].append(o)
                if label in ('contested','far_isolated'):
                    geometries.append((s.positions,s.velocities,s.ball_position,target,home))
            row['horizons']={}
            previous=None
            for U in (5.,10.,15.):
                p=pc.calculate_pitch_control(*args,replace(model,integration_horizon=U))
                z={'residual':stats(p.residual)}
                if previous is not None:
                    z['min_incidence_change']=float((p.individual_control-previous.individual_control).min())
                    z['extra_mass_error']=float(abs((p.individual_control-previous.individual_control).sum(0)-(previous.residual-p.residual)).max())
                row['horizons'][str(U)]=z;previous=p
            # Fixed-hazard readiness using one outfield home player on six targets.
            sel=np.unique(indices); keep=np.ones(22,dtype=bool)
            candidates=np.flatnonzero(home & ~s.goalkeeper_mask)
            removed=int(candidates[np.argmax(base[candidates][:,sel].sum(1))]);keep[removed]=False
            b=pc.calculate_pitch_control(s.positions,s.velocities,s.ball_position,grid.targets[sel],rates,model,True)
            reduced=pc.calculate_pitch_control(s.positions[keep],s.velocities[keep],s.ball_position,grid.targets[sel],rates[keep],model,True)
            sliced=b.cumulative_hazards[keep];ss=pc.survival_function(sliced);pp=pc.integrate_control(sliced,ss)
            critical=b.individual_control[home].sum(0)-pp[home[keep]].sum(0)
            row['readiness']={'player_id':int(s.player_ids[removed]),'H_exact':bool(np.array_equal(sliced,reduced.cumulative_hazards)),
                'p_exact':bool(np.array_equal(pp,reduced.individual_control)),
                'min_remaining_change':float((pp-b.individual_control[keep]).min()),
                'criticality_min':float(critical.min()),'criticality_max':float(critical.max()),
                'criticality_upper_slack':float((b.individual_control[removed]-critical).min())}
        if index >= 2:
            # Explicit accuracy-selected stress targets, separate from the frame selection.
            worst=row['dt_0.025']['worst_player_target'][1]
            row['stress_oracle']=[]
            for g in sorted({worst,row['dt_0.025']['worst_home_target'],
                             int(np.argmin(np.linalg.norm(grid.targets-s.ball_position,axis=1)))}):
                target=grid.targets[g]
                tau=.7+np.sqrt(np.sum((target-(s.positions+.7*s.velocities))**2,axis=1))/5
                tb=float(np.linalg.norm(target-s.ball_position)/15)
                q,res,err=oracle(tau,tb,rates,.45,10.)
                item={'index':g,'target':target.tolist(),'tau':tau.tolist(),'tb':tb,'quad_error':err,
                      'quad_mass_error':abs(q.sum()+res-1),'default_error':compare(base[:,g:g+1],q[:,None],home)}
                for dt in (.025,.01):
                    pp=pc.calculate_pitch_control(s.positions,s.velocities,s.ball_position,target[None,:],rates,
                                                  replace(model,integration_step=dt))
                    item[str(dt)]=compare(pp.individual_control,q[:,None],home)
                row['stress_oracle'].append(item)
        # Rotation equivalence, same paired target order; canonical grid reverse is also checked.
        rot=pc.calculate_pitch_control(-s.positions,-s.velocities,-s.ball_position,-grid.targets,rates,model)
        row['rotation_exact']=bool(np.array_equal(rot.individual_control,base) and np.array_equal(rot.residual,base_res))
        canonical=pc.calculate_pitch_control(-s.positions,-s.velocities,-s.ball_position,grid.targets,rates,model)
        row['canonical_rotation_error']=float(abs(canonical.individual_control[:,::-1]-base).max())
        out['snapshots'].append(row)
        print('completed',phase,key,flush=True)
        (d/f'{phase}.json').write_text(json.dumps(out,indent=2))
    out['reference']=reference_checks(geometries)
    (d/f'{phase}.json').write_text(json.dumps(out,indent=2))
    print('audit report',d/f'{phase}.json',flush=True)


if __name__=='__main__':
    if len(sys.argv) != 3 or sys.argv[2] not in ('before','after'):
        raise SystemExit(__doc__)
    run(sys.argv[1],sys.argv[2])
