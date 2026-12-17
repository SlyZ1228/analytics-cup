"""Deterministic analytical/invariant audit; no match files, network or plots.

Mathematical and API-contract tests use ordinary imports. Existing baseline
numerical expected failures remain in test_pitch_control.py unchanged.
"""
from dataclasses import asdict, replace
import math
import subprocess
import sys
import unittest
from unittest.mock import patch
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from src.models import pitch_control as pc
from src.models import fragility as fg
from fragility_audit import evaluate, team_oracle, summaries, contract_probes
from pitch_control_audit import oracle


class FragilityTests(unittest.TestCase):
    def setUp(self):
        self.u=np.array([0.,.25,.5,1.,2.])
        self.rates=np.array([3.,1.,2.])
        self.H=self.rates[:,None,None]*self.u
        self.d=np.array([True,True,False]);self.gk=np.zeros(3,dtype=bool)
        self.p=self.rates[:,None]/6*(-math.expm1(-12))

    def result(self,H=None,p=None,d=None,k=None):
        return fg.calculate_individual_criticality(self.H if H is None else H,self.p if p is None else p,
                    self.d if d is None else d,self.gk if k is None else k)

    def test_constant_hazard_full_analytical_framework(self):
        r=self.result()
        base=4/6*(-math.expm1(-12))
        removed=np.array([1/3*(-math.expm1(-6)),3/5*(-math.expm1(-10))])[:,None]
        C=base-removed;B=self.p[:2]-C;R=B/self.p[:2]
        assert_array_equal(r.defender_indices,[0,1])
        assert_allclose(r.baseline_defensive_control,[base],atol=2e-16,rtol=0)
        assert_allclose(r.removed_defensive_control,removed,atol=2e-16,rtol=0)
        assert_allclose(r.individual_criticality,C,atol=2e-16,rtol=0)
        assert_allclose(r.removal_residual[:,0],[math.exp(-6),math.exp(-10)],atol=1e-18,rtol=1e-14)
        assert_allclose(fg.calculate_absorbed_control(self.p[:2],C),B,atol=0,rtol=0)
        assert_allclose(fg.calculate_replacement_capacity(self.p[:2],C),R,atol=0,rtol=0)
        assert_allclose(fg.calculate_local_fragility(C),C.max(0),atol=0,rtol=0)
        assert_array_equal(fg.identify_critical_defenders(C,np.array([0,1])),[0])
        assert_allclose(fg.calculate_worst_case_control([base],C.max(0)),removed.min(0),atol=1e-16,rtol=0)
        for j in (0,1):
            grouped=fg.remove_defender(self.H,self.d,j)
            total=3 if j==0 else 5
            expected=np.array([2/total,(1 if j==0 else 3)/total])*(-math.expm1(-2*total))
            q=pc.integrate_control(grouped,np.exp(-total*self.u)[None,:])[:,0]
            assert_allclose(q,expected,atol=2e-16,rtol=0)
            assert_allclose(q.sum()+r.removal_residual[j,0],1,atol=1e-15,rtol=0)
        assert_allclose(self.p.sum()+math.exp(-12),1,atol=1e-15,rtol=0)

    def test_grouping_axis_order_and_no_mutation(self):
        H=self.H.copy();d=self.d.copy()
        grouped=fg.aggregate_team_hazards(H,d)
        self.assertEqual(grouped.shape,(2,1,5))
        assert_array_equal(grouped[0,0],2*self.u)
        assert_array_equal(grouped[1,0],4*self.u)
        assert_allclose(pc.integrate_control(grouped,pc.survival_function(grouped))[:,0],
                        [self.p[2,0],self.p[:2].sum()],atol=2e-16,rtol=0)
        fg.remove_defender(H,d,0)
        assert_array_equal(H,self.H);assert_array_equal(d,self.d)

    def test_nonproportional_unequal_rate_grouping_and_sliced_reference(self):
        u=np.array([0.,.03,.2,.6,1.,2.,4.])
        tau=np.array([[.7,1.2],[1.1,.8],[1.4,1.6],[.9,2.]])
        rates=np.array([2.,5.,0.,7.]);d=np.array([True,False,True,True]);k=np.array([False,False,False,True])
        H=pc.cumulative_hazards(tau,[0,.4],u,rates,.45)
        S=pc.survival_function(H);p=pc.integrate_control(H,S)
        r=self.result(H,p,d,k)
        assert_array_equal(r.defender_indices,[0,2])
        grouped=fg.aggregate_team_hazards(H,d)
        assert_allclose(pc.integrate_control(grouped,pc.survival_function(grouped)),
                        np.stack([p[~d].sum(0),p[d].sum(0)]),atol=1e-12,rtol=0)
        for row,j in enumerate(r.defender_indices):
            keep=np.arange(4)!=j;SS=pc.survival_function(H[keep]);pp=pc.integrate_control(H[keep],SS)
            gH=fg.remove_defender(H,d,j);gS=pc.survival_function(gH);gp=pc.integrate_control(gH,gS)
            assert_allclose(gp,np.stack([pp[~d[keep]].sum(0),pp[d[keep]].sum(0)]),atol=1e-12,rtol=0)
            assert_allclose(r.removed_defensive_control[row],pp[d[keep]].sum(0),atol=1e-12,rtol=0)
            self.assertTrue(np.all(SS>=S-1e-15));self.assertTrue(np.all(pp>=p[keep]-1e-12))
            C=r.individual_criticality[row]
            absorption=(pp[d[keep]]-p[keep][d[keep]]).sum(0)
            assert_allclose(p[j]-C,absorption,atol=1e-12,rtol=0)
            assert_allclose(C,pp[~d[keep]].sum(0)-p[~d].sum(0)+SS[:,-1]-S[:,-1],atol=1e-12,rtol=0)

    def test_direct_reduced_geometry_every_candidate(self):
        x=np.array([[0.,0.],[4.,1.],[-1.,2.],[2.,3.]])
        v=np.array([[.5,0],[-.2,.1],[0.,0.],[.1,-.1]])
        targets=np.array([[1.,1.],[-3.,4.],[10.,-2.]])
        rates=np.array([3.,4.,2.,1.]);d=np.array([False,True,True,True]);k=np.array([False,False,False,True])
        model=replace(pc.PitchControlModel(),integration_step=.025)
        b=pc.calculate_pitch_control(x,v,[0,0],targets,rates,model,True)
        c=self.result(b.cumulative_hazards,b.individual_control,d,k)
        for row,j in enumerate(c.defender_indices):
            keep=np.arange(4)!=j;r=pc.calculate_pitch_control(x[keep],v[keep],[0,0],targets,rates[keep],model,True)
            assert_array_equal(r.cumulative_hazards,b.cumulative_hazards[keep])
            assert_allclose(c.removed_defensive_control[row],r.individual_control[d[keep]].sum(0),atol=1e-12,rtol=0)
            assert_allclose(c.removal_residual[row],r.residual,atol=1e-12,rtol=0)

    def test_randomized_fixed_hazard_invariants(self):
        rng=np.random.default_rng(20261215)
        for trial in range(8):
            tau=rng.uniform(.7,4.,(6,5));rates=rng.uniform(0,7,6)
            H=pc.cumulative_hazards(tau,np.linspace(0,1,5),[0,.1,.4,1,2,4],rates,.45)
            d=np.array([True,False,True,False,True,False]);k=np.array([False,False,False,False,True,True])
            S=pc.survival_function(H);p=pc.integrate_control(H,S);c=self.result(H,p,d,k)
            F=fg.calculate_local_fragility(c.individual_criticality);W=fg.calculate_worst_case_control(c.baseline_defensive_control,F)
            self.assertGreaterEqual(c.individual_criticality.min(),-1e-12)
            self.assertLessEqual((c.individual_criticality-p[c.defender_indices]).max(),1e-12)
            assert_allclose(W,c.removed_defensive_control.min(0),atol=1e-12,rtol=0)
            assert_allclose(W+F,c.baseline_defensive_control,atol=1e-12,rtol=0)
            self.assertGreaterEqual(W.min(),-1e-12)
            for row,j in enumerate(c.defender_indices):
                keep=np.arange(6)!=j;SS=pc.survival_function(H[keep]);pp=pc.integrate_control(H[keep],SS)
                self.assertTrue(np.all(pp>=p[keep]-1e-12));self.assertTrue(np.all(SS>=S-1e-15))
                assert_allclose(pp.sum(0)+SS[:,-1],1,atol=1e-12,rtol=0)
                assert_allclose(c.individual_criticality[row],pp[~d[keep]].sum(0)-p[~d].sum(0)+SS[:,-1]-S[:,-1],atol=1e-12,rtol=0)

    def test_zero_hazards_and_sole_defender_with_residual(self):
        H=np.zeros((2,3,2));p=np.zeros((2,3));d=np.array([True,False]);k=np.zeros(2,dtype=bool)
        c=self.result(H,p,d,k)
        assert_array_equal(c.individual_criticality,np.zeros((1,3)))
        assert_array_equal(c.removal_residual,np.ones((1,3)))
        assert_array_equal(fg.identify_critical_defenders(c.individual_criticality,c.defender_indices),[-1]*3)
        H=np.array([[[0,.1]],[[0,.02]]]);S=pc.survival_function(H);p=pc.integrate_control(H,S)
        c=self.result(H,p,d,k)
        assert_allclose(c.individual_criticality[0],p[0],atol=1e-16,rtol=0)
        assert_array_equal(c.removed_defensive_control,np.zeros((1,1)))
        self.assertGreater(c.removal_residual[0,0],.9)
        self.assertGreater(c.removal_residual[0,0],S[0,-1])

    def test_keeper_is_baseline_backup_and_not_candidate(self):
        d=np.array([True,False,True]);k=np.array([True,False,False])
        c=self.result(d=d,k=k)
        assert_array_equal(c.defender_indices,[2])
        assert_allclose(c.baseline_defensive_control,self.p[[0,2]].sum(0),atol=0,rtol=0)
        self.assertGreater(c.removed_defensive_control[0,0],0)
        # Generic helper permits keeper removal; policy belongs to high-level candidate selection.
        fg.remove_defender(self.H,d,0)

    def test_redundant_backup_contrast_and_poor_coverage(self):
        def metrics(backup):
            rates=np.array([2.,backup,2.]);H=rates[:,None,None]*np.array([0.,1.,2.,4.])
            p=pc.integrate_control(H,pc.survival_function(H));c=self.result(H,p,self.d,self.gk)
            return p,c,fg.calculate_replacement_capacity(p[c.defender_indices],c.individual_criticality)
        poor=metrics(0.);backup=metrics(5.)
        self.assertLess(backup[1].individual_criticality[0,0],poor[1].individual_criticality[0,0])
        self.assertGreater(backup[2][0,0],poor[2][0,0])
        self.assertGreater(backup[1].baseline_defensive_control[0],poor[1].baseline_defensive_control[0])
        weak_rates=np.array([.0001,0.,10.]);H=weak_rates[:,None,None]*[0.,1.,2.]
        p=pc.integrate_control(H,pc.survival_function(H));c=self.result(H,p,self.d,self.gk)
        self.assertLess(c.baseline_defensive_control[0],1e-4)
        self.assertLess(fg.calculate_local_fragility(c.individual_criticality)[0],1e-4)

    def test_interleaved_candidate_original_indices_ties_and_sentinel(self):
        indices=np.array([2,5,8]);C=np.array([[.2,.1,0.],[.2,.3,0.],[.1,.2,0.]])
        assert_array_equal(fg.identify_critical_defenders(C,indices),[2,5,-1])
        threshold=1e-6
        values=np.array([[np.nextafter(threshold,0),threshold,np.nextafter(threshold,1)]])
        assert_array_equal(fg.identify_critical_defenders(values,np.array([8])),[-1,8,8])
        # Ties follow first candidate occurrence; labels are original indices, not IDs/shirts.
        assert_array_equal(fg.identify_critical_defenders(C[[1,0,2]],indices[[1,0,2]]),[5,5,-1])

    def test_player_and_target_permutation_equivariance(self):
        rng=np.random.default_rng(20261215);N,G=6,7
        H=pc.cumulative_hazards(rng.uniform(.7,4,(N,G)),np.arange(G)/4,[0,.1,.4,1,2,5],np.arange(N)+1.,.45)
        p=pc.integrate_control(H,pc.survival_function(H));d=np.array([False,True,False,True,True,False]);k=np.array([False,False,False,False,True,False])
        c=self.result(H,p,d,k);pi=np.array([4,0,3,5,1,2]);gi=rng.permutation(G)
        b=self.result(H[pi][:,gi],p[pi][:,gi],d[pi],k[pi])
        original_rows=pi[b.defender_indices]
        for row,j in enumerate(original_rows):
            base_row=int(np.flatnonzero(c.defender_indices==j)[0])
            assert_allclose(b.individual_criticality[row],c.individual_criticality[base_row,gi],atol=1e-12,rtol=0)

    def test_replacement_thresholds_one_and_two_dimensions(self):
        p=np.array([0.,.009,np.nextafter(.01,0),.01,.5]);C=p*.25
        for a,b in ((p,C),(p[None,:],C[None,:])):
            r=fg.calculate_replacement_capacity(a,b)
            self.assertTrue(np.isnan(r.ravel()[:3]).all())
            assert_allclose(r.ravel()[3:],[.75,.75],atol=1e-15,rtol=0)
        # Helper is independent of any name `p` defined in the module/demo.
        with patch.object(fg,'p',np.full((99,99),99.),create=True):
            assert_allclose(fg.calculate_replacement_capacity(np.array([.5]),np.array([.2])),[.6],atol=1e-15,rtol=0)

    def test_replacement_roundoff_is_denominator_amplified(self):
        p=np.array([1e-6]);C=np.array([5e-7]);eps=1e-12
        r=fg.calculate_replacement_capacity(p,C,1e-8)
        changed=fg.calculate_replacement_capacity(p,C+eps,1e-8)
        assert_allclose(abs(changed-r),[eps/p[0]],atol=1e-16,rtol=1e-10)
        with self.assertRaises(ValueError):
            fg.calculate_absorbed_control([.1],np.array([.2]))
        # Accepted roundoff remains visible rather than being clipped.
        assert_array_equal(fg.calculate_absorbed_control([.1],np.array([.1+1e-13])),np.array([.1])-np.array([.1+1e-13]))

    def spatial_fixture(self):
        # Candidate rows 1/3; noncandidate row 4 supplies remaining keeper control.
        p=np.array([[.05,.05],[.5,.1],[.05,.05],[.1,.3],[.2,.2]])
        C=np.array([[.4,0.],[0.,.2]]);P=np.array([.8,.6]);ids=np.array([1,3])
        residual=np.broadcast_to(1-p.sum(0),C.shape).copy()
        result=fg.DefensiveCriticalityResult(ids,P,C,P[None,:]-C,residual)
        return p,result

    def test_spatial_analytical_fixture_all_fields(self):
        p,c=self.spatial_fixture();s=fg.aggregate_spatial_fragility(c,p,np.array([3.,1.]))
        assert_array_equal(s.defender_indices,[1,3])
        for name,expected in [('individual_control',[.4,.15]),('individual_criticality',[.3,.05]),
                             ('absorbed_control',[.1,.1]),('replacement_capacity',[.25,2/3])]:
            assert_allclose(getattr(s,name),expected,atol=1e-15,rtol=0)
        for name,expected in [('defensive_control',.75),('mean_local_fragility',.35),('max_individual_criticality',.30),
                             ('dependency_concentration',6/7),('local_worst_case_control',.40),('global_worst_case_control',.45)]:
            self.assertAlmostEqual(getattr(s,name),expected,places=14)
        self.assertEqual(s.critical_defender_idx,1)
        wrong=fg.spatial_average((p[c.defender_indices]-c.individual_criticality)/p[c.defender_indices],[3.,1.])
        self.assertGreater(abs(wrong-s.replacement_capacity).max(),.01)
        assert_allclose(s.global_worst_case_control,fg.spatial_average(c.removed_defensive_control,[3.,1.]).min(),atol=1e-15,rtol=0)

    def test_spatial_uniform_single_target_zero_weights_and_scaling(self):
        p,c=self.spatial_fixture()
        for weights in (np.ones(2),np.array([1.,0.]),np.array([0.,1.]),np.array([3.,1.])):
            a=fg.aggregate_spatial_fragility(c,p,weights);b=fg.aggregate_spatial_fragility(c,p,weights*17)
            for key in asdict(a):assert_allclose(getattr(a,key),getattr(b,key),atol=1e-15,rtol=0,equal_nan=True)
            self.assertLessEqual(a.max_individual_criticality,a.mean_local_fragility+1e-15)
            self.assertLessEqual(a.mean_local_fragility,a.defensive_control+1e-15)
            self.assertLessEqual(a.local_worst_case_control,a.global_worst_case_control+1e-15)
        single=fg.aggregate_spatial_fragility(c,p,np.array([1.,0.]))
        assert_allclose(single.individual_control,p[c.defender_indices,0],atol=0,rtol=0)

    def test_spatial_permutation_and_ratio_of_sums_unmasked(self):
        p,c=self.spatial_fixture();w=np.array([3.,1.]);g=np.array([1,0])
        perm=fg.DefensiveCriticalityResult(c.defender_indices,c.baseline_defensive_control[g],c.individual_criticality[:,g],c.removed_defensive_control[:,g],c.removal_residual[:,g])
        a=fg.aggregate_spatial_fragility(c,p,w);b=fg.aggregate_spatial_fragility(perm,p[:,g],w[g])
        for k in asdict(a):assert_allclose(getattr(a,k),getattr(b,k),atol=1e-15,rtol=0,equal_nan=True)
        # Both locations below pointwise .01 still contribute to aggregate J/I.
        p=np.array([[.001,.002]]);C=np.array([[.0002,.0003]]);P=p[0].copy()
        result=fg.DefensiveCriticalityResult(np.array([0]),P,C,P-C,1-(P-C))
        s=fg.aggregate_spatial_fragility(result,p,np.ones(2))
        self.assertTrue(np.isfinite(s.replacement_capacity[0]));self.assertAlmostEqual(s.replacement_capacity[0],5/6,places=14)

    def test_distributed_and_concentrated_dependency(self):
        P=np.ones(2)
        values=[]
        # Each fixture has coherent first-control mass; the loss oracles are unchanged.
        for p,C in ((np.array([[.6,.4],[.4,.6]]),np.diag([.6,.6])),
                    (np.array([[.6,.6],[.4,.4]]),np.array([[.6,.6],[0.,0.]]))):
            c=fg.DefensiveCriticalityResult(np.array([0,1]),P,C,P-C,np.zeros_like(C))
            s=fg.aggregate_spatial_fragility(c,p,np.ones(2));values.append(s)
        self.assertEqual(values[0].mean_local_fragility,values[1].mean_local_fragility)
        assert_allclose([s.max_individual_criticality for s in values],[.3,.6],atol=0,rtol=0)
        assert_allclose([s.dependency_concentration for s in values],[.5,1.],atol=0,rtol=0)

    def test_spatial_thresholds_nan_and_tie_behavior(self):
        for value in (np.nextafter(1e-6,0),1e-6,np.nextafter(1e-6,1)):
            p=np.array([[value]]);C=p*.5;P=p[0]
            c=fg.DefensiveCriticalityResult(np.array([7]),P,C,P-C,1-(P-C))
            allp=np.zeros((8,1));allp[7]=p[0]
            s=fg.aggregate_spatial_fragility(c,allp,[1.])
            self.assertEqual(np.isfinite(s.replacement_capacity[0]),value>=1e-6)
            self.assertTrue(np.isnan(s.dependency_concentration));self.assertEqual(s.critical_defender_idx,-1)
        C=np.array([[1e-6],[1e-6]]);p=np.ones((5,1))*.1;P=np.array([.3])
        c=fg.DefensiveCriticalityResult(np.array([2,4]),P,C,P-C,np.full_like(C,.5))
        s=fg.aggregate_spatial_fragility(c,p,[1.])
        self.assertEqual(s.critical_defender_idx,2);self.assertEqual(s.dependency_concentration,1)

    def test_zero_spatial_denominators_keep_nan_and_sentinel(self):
        C=np.zeros((2,2));P=np.zeros(2);p=np.zeros((6,2))
        c=fg.DefensiveCriticalityResult(np.array([2,5]),P,C,C.copy(),np.ones_like(C))
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            summary=fg.aggregate_spatial_fragility(c,p,np.ones(2))
        self.assertTrue(np.isnan(summary.replacement_capacity).all())
        self.assertTrue(np.isnan(summary.dependency_concentration))
        self.assertEqual(summary.critical_defender_idx,-1)
        assert_allclose([summary.defensive_control,summary.mean_local_fragility,
                         summary.local_worst_case_control,summary.global_worst_case_control],0,atol=0,rtol=0)

    def test_gaussian_analytic_values_and_symmetries(self):
        points=np.array([[0.,0.],[15.,0.],[-15.,0.],[0.,15.],[30.,0.]])
        w=fg.ball_proximity_weights(points,np.zeros(2))
        assert_allclose(w,[1,math.exp(-.5),math.exp(-.5),math.exp(-.5),math.exp(-2)],atol=1e-16,rtol=1e-15)
        assert_array_equal(fg.uniform_weights(points),np.ones(5,dtype=np.float64))
        self.assertEqual(fg.uniform_weights(points).dtype,np.float64)
        shift=np.array([7.,-3.])
        assert_allclose(w,fg.ball_proximity_weights(points+shift,shift),atol=1e-16,rtol=0)
        assert_array_equal(w,fg.ball_proximity_weights(-points,np.zeros(2)))
        self.assertTrue(np.all(fg.ball_proximity_weights(points,np.zeros(2),20)>=fg.ball_proximity_weights(points,np.zeros(2),10)))

    def test_spatial_average_final_axis_and_numeric_types(self):
        w=np.array([3.,1.]);surface=np.arange(12.).reshape(2,3,2)
        assert_allclose(fg.spatial_average(surface,w),(3*surface[...,0]+surface[...,1])/4,atol=0,rtol=0)
        self.assertAlmostEqual(fg.spatial_average(np.array([2,6]),w),3)
        self.assertEqual(fg.spatial_average(surface,w).shape,(2,3))

    def test_noncontiguous_readonly_workspaces_unchanged(self):
        H=np.repeat(self.H,4,axis=1)[:,::2,:];p=np.repeat(self.p,4,axis=1)[:,::2]
        originals=[a.copy() for a in (H,p,self.d,self.gk)]
        for a in (H,p,self.d,self.gk):a.setflags(write=False)
        c=self.result(H,p);fg.aggregate_spatial_fragility(c,p,np.ones(2))
        for a,b in zip((H,p,self.d,self.gk),originals):assert_array_equal(a,b)

    def test_removal_valid_index_types_and_explicit_errors(self):
        for idx in (0,np.int64(0),np.int32(0),np.uint32(0)):fg.remove_defender(self.H,self.d,idx)
        for idx in (True,np.bool_(True),0.,np.float64(0),[0]):
            with self.assertRaises(TypeError):fg.remove_defender(self.H,self.d,idx)
        for idx in (-1,3):
            with self.assertRaises(IndexError):fg.remove_defender(self.H,self.d,idx)
        with self.assertRaises(ValueError):fg.remove_defender(self.H,self.d,2)
        for mask in (True,np.ones(3),np.ones((3,1),dtype=bool),np.ones(2,dtype=bool)):
            with self.assertRaises(ValueError):fg.aggregate_team_hazards(self.H,mask)

    def test_nonfinite_or_negative_H_reaches_baseline_validation(self):
        for bad in (np.full_like(self.H,np.nan),np.full_like(self.H,np.inf),-self.H):
            with self.assertRaises(ValueError):self.result(H=bad)

    def test_independent_continuous_criticality_and_refinement(self):
        tau=np.array([.7,1.2,1.7]);rates=np.array([4.3,2.,4.3]);d=self.d
        base,res,err=team_oracle(tau,.3,rates,d,5,.45)
        rem,rr,err2=team_oracle(tau,.3,rates,d,5,.45,0)
        q,qr,_=oracle(tau,.3,rates,.45,5)
        assert_allclose(base,[q[~d].sum(),q[d].sum()],atol=1e-10,rtol=0)
        expected=base[1]-rem[1];errors=[]
        for dt in (.05,.01):
            u=pc.init_time_grid(5,dt);H=pc.cumulative_hazards(tau[:,None],[.3],u,rates,.45)
            p=pc.integrate_control(H,pc.survival_function(H));c=self.result(H,p)
            errors.append(abs(c.individual_criticality[0,0]-expected))
        self.assertLess(errors[1],errors[0]/10);self.assertLess(errors[1],1e-4)
        self.assertLess(max(err,err2),1e-9)

    def test_batching_equal_to_unsplit_pipeline(self):
        x=np.array([[0.,0.],[5.,2.],[-3.,1.],[1.,-2.]])
        v=np.zeros_like(x);targets=np.column_stack([np.arange(11.),np.linspace(-2,2,11)])
        rates=np.array([4.3,2.,5.,3.]);d=np.array([True,False,True,True]);k=np.array([True,False,False,False])
        model=replace(pc.PitchControlModel(),integration_step=.025)
        a=evaluate(x,v,np.zeros(2),targets,rates,d,k,model,batch=50)
        b=evaluate(x,v,np.zeros(2),targets,rates,d,k,model,batch=3)
        for key in a:
            if key!='summaries':assert_array_equal(a[key],b[key])
        for scheme in a['summaries']:
            for key in a['summaries'][scheme]:assert_allclose(a['summaries'][scheme][key],b['summaries'][scheme][key],atol=0,rtol=0,equal_nan=True)

    def test_finite_horizon_criticality_need_not_increase(self):
        # No attackers: eventually a backup defender absorbs all loss; short-U C > long-U C.
        d=np.array([True,True,False]);k=np.array([False,True,False]);values=[]
        for U in (1.,10.):
            u=np.array([0.,U]);H=np.array([2*u,.1*u,0*u])[:,None,:]
            p=pc.integrate_control(H,pc.survival_function(H));c=self.result(H,p,d,k)
            values.append(c.individual_criticality[0,0])
            self.assertGreater(c.removal_residual[0,0],pc.survival_function(H)[0,-1])
        self.assertGreater(values[0],values[1])


class ConfirmedProductionDefects(unittest.TestCase):
    """Ordinary regressions for the six software defects found by the audit."""

    def test_normal_import_high_level_call_is_usable(self):
        """Imported functions must work without running the demo or injecting globals."""
        H=np.array([[[0.,1.]],[[0.,1.]]]);p=pc.integrate_control(H,pc.survival_function(H))
        result=fg.calculate_individual_criticality(H,p,np.array([True,False]),np.array([False,False]))
        self.assertEqual(result.individual_criticality.shape,(1,1))

    def test_removal_rejects_numeric_membership_mask(self):
        """Reject numeric flags before they can become repeated fancy indices."""
        H=np.arange(6.,dtype=float).reshape(3,1,2)
        with self.assertRaises(ValueError):fg.remove_defender(H,np.array([1,1,0]),0)

    def test_spatial_average_rejects_negative_weights(self):
        """Reject negative emphasis instead of producing negative control."""
        with self.assertRaises(ValueError):fg.spatial_average(np.array([.2,.8]),np.array([2.,-1.]))

    def test_gaussian_rejects_nonpositive_bandwidth(self):
        """Reject negative bandwidth instead of treating it as a positive one."""
        with self.assertRaises(ValueError):fg.ball_proximity_weights(np.array([[0.,0.],[15.,0.]]),np.zeros(2),-15.)

    def test_criticality_rejects_inconsistent_baseline_probabilities(self):
        """Matching shapes do not establish that supplied p was integrated from H."""
        H=np.array([[[0.,1.]],[[0.,1.]],[[0.,1.]]])
        with self.assertRaises(ValueError):
            fg.calculate_individual_criticality(H,np.zeros((3,1)),np.array([True,True,False]),np.zeros(3,dtype=bool))

    def test_absorbed_control_rejects_broadcast_trap(self):
        """Reject different candidate/target axes before broadcasting."""
        with self.assertRaises(ValueError):fg.calculate_absorbed_control(np.ones((2,1))*.5,np.ones(3)*.1)


class ValidationContracts(unittest.TestCase):
    def baseline(self):
        u=np.array([0.,.1,.5,1.,2.])
        # Two candidates plus strong keeper backup and one attacker.
        rates=np.array([[2.,3.],[3.,2.],[8.,8.],[1.,1.]])
        H=rates[:,:,None]*u
        p=pc.integrate_control(H,pc.survival_function(H))
        return H,p,np.array([True,True,True,False]),np.array([False,False,True,False])

    def test_fast_mass_check_is_necessary_not_full_provenance(self):
        H,p,d,k=self.baseline()
        self.assertIsNone(fg.validate_baseline_consistency(H,p))
        for wrong in (p[[1,0,2,3]],p[:,::-1]):
            # Same total mass and team total: fast path cannot certify row/target origin.
            assert_allclose(wrong.sum(0),p.sum(0),atol=1e-12,rtol=0)
            fg.calculate_individual_criticality(H,wrong,d,k)
            with self.assertRaisesRegex(ValueError,'same-grid'):
                fg.validate_baseline_consistency(H,wrong)

    def test_mass_nonfiniteness_and_probability_domains_reject(self):
        H,p,d,k=self.baseline()
        for wrong in (np.zeros_like(p),p*.5,np.full_like(p,np.nan),np.full_like(p,np.inf),
                      -np.ones_like(p),np.ones_like(p)*1.1,p[:2],p[:,0]):
            with self.subTest(shape=wrong.shape):
                with self.assertRaises(ValueError):fg.calculate_individual_criticality(H,wrong,d,k)
        for Hbad in (H[:,:,1:],H[:,:,0:1],H[:,:,0:0],-H,H[:,:,::-1]):
            with self.assertRaises(ValueError):fg.calculate_individual_criticality(Hbad,p,d,k)

    def test_both_teams_and_candidate_policy(self):
        H,p,d,k=self.baseline()
        for defense,keepers in ((np.zeros(4,dtype=bool),k),(np.ones(4,dtype=bool),k),
                                (d,np.ones(4,dtype=bool))):
            with self.assertRaises(ValueError):fg.calculate_individual_criticality(H,p,defense,keepers)
        # Low-level grouping/removal retains zero hazard groups and singleton queries.
        single=np.ones((1,2,1))
        assert_array_equal(fg.aggregate_team_hazards(single,[True]),np.stack([np.zeros((2,1)),single[0]]))
        assert_array_equal(fg.remove_defender(single,[True],np.int32(0)),np.zeros((2,2,1)))

    def test_mask_domains_before_complement_or_indexing(self):
        H,p,d,k=self.baseline()
        for bad in (True,[1,1,1,0],np.ones((4,1),dtype=bool),np.ones(3,dtype=bool),
                    np.ma.array(d,mask=[True,False,False,False])):
            with self.subTest(mask=repr(bad)):
                with self.assertRaises(ValueError):fg.calculate_individual_criticality(H,p,bad,k)
                with self.assertRaises(ValueError):fg.calculate_individual_criticality(H,p,d,bad)

    def test_numeric_promotion_before_arithmetic(self):
        for dtype in (np.int16,np.float32):
            H=np.array([[[0,1,3]],[[0,2,4]],[[0,3,5]]],dtype=dtype)
            expected=fg.aggregate_team_hazards(H.astype(np.float64),[True,True,False])
            actual=fg.aggregate_team_hazards(H,[True,True,False])
            self.assertEqual(actual.dtype,np.float64);assert_array_equal(actual,expected)
            p=np.array([1,0],dtype=dtype);C=np.array([0,0],dtype=dtype)
            result=fg.calculate_replacement_capacity(p,C)
            self.assertEqual(result.dtype,np.float64);assert_allclose(result,[1,np.nan],atol=0,rtol=0,equal_nan=True)
        actual=fg.ball_proximity_weights(np.array([[200,0]],dtype=np.int16),np.array([-200,0],dtype=np.int16),100)
        assert_allclose(actual,[math.exp(-8)],atol=1e-15,rtol=0)
        assert_allclose(fg.calculate_replacement_capacity([.1],[.02]),[.8],atol=1e-15,rtol=0)

    def test_rejects_nonreal_or_missing_numeric_data(self):
        for value in ([True,.1],np.array([.1],dtype=object),['.1'],[1j],[None],
                      np.ma.array([.1],mask=[True])):
            with self.subTest(value=repr(value)):
                with self.assertRaises((TypeError,ValueError)):fg.calculate_absorbed_control(value,np.zeros(np.asarray(value).shape))
        for value in ([[True,0]],[[1j,0]],[[None,0]]):
            with self.assertRaises((TypeError,ValueError)):fg.uniform_weights(value)

    def test_threshold_scalar_contract_and_inclusive_one(self):
        for bad in (0,-1,1.1,np.nan,np.inf,True,np.array(.01),[.01],1j):
            with self.subTest(threshold=repr(bad)):
                with self.assertRaises((TypeError,ValueError)):fg.calculate_replacement_capacity([.5],[.1],bad)
                with self.assertRaises((TypeError,ValueError)):fg.identify_critical_defenders([[.2]],[0],bad)
        assert_array_equal(fg.calculate_replacement_capacity([1.],[0.],np.float64(1)),[1.])
        assert_array_equal(fg.identify_critical_defenders([[1.]],[0],1),[0])

    def test_mapping_signed_unique_nonnegative_bounded(self):
        p,c=FragilityTests().spatial_fixture()
        for ids in (np.array([1,3],dtype=np.uint64),[1.,3.],[True,False],[1,1],[-1,3],[1,5],[[1,3]],[1]):
            bad=replace(c,defender_indices=np.asarray(ids))
            with self.subTest(indices=ids):
                with self.assertRaises((TypeError,ValueError)):fg.aggregate_spatial_fragility(bad,p,[3.,1.])
        for ids in (np.array([1],dtype=np.uint64),[-1],[1.],[True]):
            with self.assertRaises((TypeError,ValueError)):fg.identify_critical_defenders([[.1]],ids)

    def test_every_result_field_checked_at_aggregation(self):
        p,c=FragilityTests().spatial_fixture()
        cases=[('individual_criticality',np.full((2,2),np.nan)),('individual_criticality',c.individual_criticality+.01),
               ('baseline_defensive_control',np.zeros(2)),('baseline_defensive_control',np.ones((1,2))),
               ('removed_defensive_control',np.zeros((2,1))),('removed_defensive_control',np.full((2,2),np.inf)),
               ('removed_defensive_control',c.removed_defensive_control+.01),
               ('removal_residual',np.zeros((2,2))),('removal_residual',np.full((2,2),1.1)),
               ('removal_residual',np.full((2,1),.5))]
        for field,value in cases:
            with self.subTest(field=field,shape=value.shape):
                with self.assertRaises(ValueError):fg.aggregate_spatial_fragility(replace(c,**{field:value}),p,[3.,1.])
        with self.assertRaises(ValueError):fg.aggregate_spatial_fragility(c,p+.5,[3.,1.])
        with self.assertRaises(TypeError):fg.aggregate_spatial_fragility(None,p,[3.,1.])

    def test_surface_weights_and_geometry_contracts(self):
        for weights in ([0,0],[-1,2],[np.nan,1],[np.inf,1],[1],[[1,1]],[]):
            with self.subTest(weights=weights):
                with self.assertRaises((TypeError,ValueError)):fg.spatial_average([.2,.8],weights)
        for surface in (np.array([]),np.zeros((0,2)),np.array([np.nan,.8]),1.):
            with self.assertRaises(ValueError):fg.spatial_average(surface,[1.,1.])
        for bw in (0,-1,np.nan,np.inf,True,np.array(15),[15]):
            with self.assertRaises((TypeError,ValueError)):fg.ball_proximity_weights([[0,0]],[0,0],bw)
        for ball in ([[0,0]],np.zeros((2,3)),[],[np.inf,0]):
            with self.assertRaises(ValueError):fg.ball_proximity_weights([[0,0]],ball)
        for targets in ([],[[0,0,0]],[0,0],[[np.nan,0]]):
            with self.assertRaises(ValueError):fg.uniform_weights(targets)
        zeros=fg.ball_proximity_weights([[10000.,10000.]],[0.,0.],1)
        assert_array_equal(zeros,[0.])
        with self.assertRaises(ValueError):fg.spatial_average([.5],zeros)

    def test_arithmetic_overflow_is_explicit(self):
        cases=[lambda:fg.aggregate_team_hazards(np.full((2,1,1),1e308),[True,True]),
               lambda:fg.ball_proximity_weights([[1e308,0]],[0,0]),
               lambda:fg.ball_proximity_weights([[1,0]],[0,0],1e308),
               lambda:fg.ball_proximity_weights([[1,0]],[0,0],1e-300),
               lambda:fg.spatial_average([.2,.8],[1e308,1e308])]
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            for fn in cases:
                with self.assertRaises(FloatingPointError):fn()

    def test_denominator_propagated_roundoff_is_not_clipped(self):
        p=np.array([1e-6,1e-6]);C=np.array([-1e-13,1e-6+1e-13])
        R=fg.calculate_replacement_capacity(p,C,1e-6)
        assert_array_equal(R,(p-C)/p)
        self.assertGreater(R[0],1);self.assertLess(R[1],0)
        for bad in (-2e-12,1e-6+2e-12):
            with self.assertRaises(ValueError):fg.calculate_replacement_capacity([1e-6],[bad],1e-6)
        # A valid ratio must not fail because the guard's atol/p would overflow.
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            assert_array_equal(fg.calculate_replacement_capacity([1e-320],[0.],1e-320),[1.])
            assert_allclose(fg.calculate_replacement_capacity([1e-300],[-1e-12],1e-300),[1e288],atol=0,rtol=1e-15)

    def test_fresh_optimized_python_import_and_validation(self):
        code='''
import sys
import numpy as np
from src.models import fragility as fg, pitch_control as pc
H=np.array([[[0.,1.]],[[0.,1.]]]);p=pc.integrate_control(H,pc.survival_function(H))
r=fg.calculate_individual_criticality(H,p,np.array([True,False]),np.array([False,False]))
if r.individual_criticality.shape != (1,1): raise RuntimeError('ordinary call failed')
fg.validate_baseline_consistency(H,p)
for fn in (lambda: fg.remove_defender(H,[1,0],0), lambda: fg.spatial_average([.2,.8],[-1,2]), lambda: fg.calculate_replacement_capacity([.1],[.2])):
    try: fn()
    except (ValueError,TypeError): pass
    else: raise RuntimeError('guard disabled under -O')
if any(name in sys.modules for name in ('polars','src.data.snapshots','matplotlib.pyplot')): raise RuntimeError('provider import leaked')
'''
        result=subprocess.run([sys.executable,'-B','-O','-c',code],capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)

    def test_persistent_adversarial_probes_assert_contracts(self):
        probes=contract_probes()
        self.assertGreaterEqual(len(probes),63)
        self.assertTrue(all(v['passed'] for v in probes.values()))
        self.assertTrue(all(not v['warnings'] for v in probes.values()))


if __name__=='__main__':
    unittest.main()
