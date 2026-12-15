"""Independent numerical/contract checks; no local match data or plots required.

Run: python -B -m unittest discover -s tests -p test_pitch_control.py -v
The expected failures document numerical limitations left for the developer.
"""
import ast
from dataclasses import FrozenInstanceError, fields, replace
import math
from pathlib import Path
import subprocess
import sys
import unittest
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.integrate import cumulative_trapezoid, quad

from src.models import pitch_control as pc
from pitch_control_audit import oracle, scalar_h


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.model = pc.PitchControlModel()
        self.x = np.array([[0., 0.], [5., 1.], [-2., 3.]])
        self.v = np.array([[1., 0.], [-.5, .2], [0., -.1]])
        self.ball = np.array([1., 2.])
        self.targets = np.array([[0., 1.], [4., 3.], [-1., 0.], [7., 8.], [-5., 4.]])
        self.rates = np.array([2., 4.3, 6.])

    def evaluate(self, **kw):
        args = dict(positions=self.x, velocities=self.v, ball_position=self.ball,
                    targets=self.targets, control_rates=self.rates, model=self.model)
        args.update(kw)
        return pc.calculate_pitch_control(**args)

    def assert_mass(self, p, residual):
        self.assertTrue(np.isfinite(p).all())
        self.assertGreaterEqual(p.min(), -1e-12)
        self.assertLessEqual(p.max(), 1 + 1e-12)
        assert_allclose(p.sum(0) + residual, 1., atol=1e-12, rtol=0)

    def test_configuration_defaults_freezing_replace(self):
        self.assertEqual([getattr(self.model, f.name) for f in fields(self.model)],
                         [.7, 5, .45, 15, 4.3, 4.3, .05, 10, 2.5])
        with self.assertRaises(FrozenInstanceError):
            self.model.max_speed = 6
        self.assertEqual(replace(self.model, reaction_time=0).reaction_time, 0)
        self.assertEqual(replace(self.model, max_speed=np.float64(6)).max_speed, 6)
        for f in fields(self.model):
            for bad in (-1, np.nan, np.inf, -np.inf, True, '2', None, [2], np.array(2), 2j):
                with self.subTest(field=f.name, bad=bad):
                    with self.assertRaises((ValueError, TypeError)):
                        replace(self.model, **{f.name: bad})
            if f.name != 'reaction_time':
                with self.assertRaises(ValueError):
                    replace(self.model, **{f.name: 0})

    def test_spatial_grid_area_order_symmetry_and_rotation(self):
        for length, width, spacing in ((105,68,2.5),(13,7,3),(1,2,10),(.001,.002,.003)):
            with self.subTest(size=(length,width,spacing)):
                g=pc.init_grid(length,width,spacing)
                nx,ny=math.ceil(length/spacing),math.ceil(width/spacing)
                self.assertEqual(g.shape,(ny,nx))
                assert_allclose(g.x_centers,-g.x_centers[::-1],atol=1e-14,rtol=1e-14)
                assert_allclose(g.y_centers,-g.y_centers[::-1],atol=1e-14,rtol=1e-14)
                assert_allclose(g.targets,-g.targets[::-1],atol=1e-14,rtol=1e-14)
                assert_array_equal(g.targets[:,0],np.tile(g.x_centers,ny))
                assert_array_equal(g.targets[:,1],np.repeat(g.y_centers,nx))
                assert_allclose(np.diff(g.x_edges),length/nx,atol=1e-14,rtol=1e-14)
                assert_allclose(np.diff(g.y_edges),width/ny,atol=1e-14,rtol=1e-14)
                assert_allclose(g.cell_area*nx*ny,length*width,atol=1e-12,rtol=1e-14)
                assert_array_equal(g.x_edges[[0,-1]],[-length/2,length/2])
                assert_array_equal(g.y_edges[[0,-1]],[-width/2,width/2])
                self.assertTrue(np.all((g.x_centers>g.x_edges[:-1])&(g.x_centers<g.x_edges[1:])))
                self.assertTrue(np.all((g.y_centers>g.y_edges[:-1])&(g.y_centers<g.y_edges[1:])))
                gradient=(2*g.targets[:,0]+3*g.targets[:,1]).reshape(g.shape)
                assert_allclose(gradient,2*g.x_centers[None,:]+3*g.y_centers[:,None],atol=0,rtol=0)
        self.assertEqual(pc.init_grid(105,68,2.5).shape,(28,42))

    def test_time_grid_convention(self):
        for horizon,step in ((10,.05),(1,.3),(1,.25),(.1,1)):
            with self.subTest(horizon=horizon,step=step):
                u=pc.init_time_grid(horizon,step)
                self.assertEqual(len(u),math.ceil(horizon/step)+1)
                self.assertEqual(u[0],0);self.assertEqual(u[-1],horizon)
                self.assertTrue(np.all(np.diff(u)>0))
                self.assertLessEqual(np.diff(u).max(),step+1e-14)
                assert_allclose(np.diff(u),horizon/(len(u)-1),atol=1e-14,rtol=1e-14)

    def test_grid_invalid_scalars_and_unrepresentable_sizes(self):
        for bad in (0,-1,np.nan,np.inf,-np.inf,True,'1',None,[1],np.array(1),1j):
            for f,args in ((pc.init_grid,(bad,1,1)),(pc.init_grid,(1,bad,1)),
                           (pc.init_grid,(1,1,bad)),(pc.init_time_grid,(bad,1)),(pc.init_time_grid,(1,bad))):
                with self.subTest(f=f.__name__,args=args):
                    with self.assertRaises((ValueError,TypeError)):f(*args)
        for f,args in ((pc.init_grid,(1e308,1.,1e-308)),(pc.init_grid,(1e10,1e10,1.)),
                       (pc.init_time_grid,(1.,1e-308)),(pc.init_grid,(1e-320,1e-320,1.))):
            with self.assertRaises((ValueError,FloatingPointError)):f(*args)

    def test_hand_geometry_and_ball_times(self):
        assert_allclose(pc.time_to_intercept([[0,0]],[[0,0]],[[3,4]],.7,5),[[1.7]],atol=1e-15,rtol=0)
        assert_allclose(pc.time_to_intercept([[0,0]],[[2,0]],[[1.4,0]],.7,5),[[.7]],atol=1e-15,rtol=0)
        assert_allclose(pc.time_to_intercept([[0,0]],[[7,8]],[[3,4]],0,5),[[1]],atol=1e-15,rtol=0)
        toward=pc.time_to_intercept([[0,0]],[[1,0]],[[10,0]],.7,5)[0,0]
        away=pc.time_to_intercept([[0,0]],[[-1,0]],[[10,0]],.7,5)[0,0]
        self.assertLess(toward,away)
        assert_array_equal(pc.time_to_intercept([[0,0],[0,0]],[[0,0],[0,0]],[[3,4]],.7,5)[0],
                           pc.time_to_intercept([[0,0],[0,0]],[[0,0],[0,0]],[[3,4]],.7,5)[1])
        assert_allclose(pc.ball_arrival_times([0,0],[[0,0],[9,12],[18,24]],15),[0,1,2],atol=0,rtol=0)

    def test_geometry_broadcast_and_nonfinite_traps(self):
        for name,bad in [('positions',np.zeros(2)),('positions',np.zeros((0,2))),
                         ('velocities',np.zeros(2)),('velocities',np.zeros((1,2))),
                         ('velocities',np.zeros((3,3))),('targets',np.zeros((2,5))),
                         ('targets',np.zeros((0,2))),('positions',np.full((3,2),np.nan)),
                         ('velocities',np.full((3,2),np.inf)),('targets',np.full((5,2),np.inf))]:
            args=dict(positions=self.x,velocities=self.v,targets=self.targets,reaction_time=.7,max_speed=5)
            args[name]=bad
            with self.subTest(name=name,shape=bad.shape):
                with self.assertRaisesRegex(ValueError,name):pc.time_to_intercept(**args)
        for ball in (np.zeros((1,2)),np.zeros((5,2)),[np.nan,0],[0,np.inf],[]):
            with self.assertRaisesRegex(ValueError,'ball_position'):
                pc.ball_arrival_times(ball,self.targets,15)
        for target in ([],np.zeros((5,3)),np.full((5,2),np.nan)):
            with self.assertRaisesRegex(ValueError,'targets'):pc.ball_arrival_times([0,0],target,15)
        for kw in ({'reaction_time':-1},{'max_speed':0},{'max_speed':True},{'reaction_time':np.inf}):
            args=dict(positions=self.x,velocities=self.v,targets=self.targets,reaction_time=.7,max_speed=5);args.update(kw)
            with self.assertRaises((ValueError,TypeError)):pc.time_to_intercept(**args)
        for speed in (0,-1,np.inf,True):
            with self.assertRaises((ValueError,TypeError)):pc.ball_arrival_times([0,0],self.targets,speed)

    def test_array_types_and_float64_promotion(self):
        for dtype in (np.int16,np.uint32,np.float32,np.float64):
            x=self.x.astype(dtype);v=np.zeros_like(x);t=np.array([[3,4],[7,8]],dtype=dtype)
            expected=pc.time_to_intercept(x.astype(float),v.astype(float),t.astype(float),.7,5)
            actual=pc.time_to_intercept(x,v,t,.7,5)
            self.assertEqual(actual.dtype,np.float64)
            assert_array_equal(actual,expected)
        # int16 subtraction overflows if promotion happens too late.
        assert_allclose(pc.ball_arrival_times(np.array([-30000,0],dtype=np.int16),
                                             np.array([[30000,0]],dtype=np.int16),15),[4000],atol=0,rtol=0)
        for value in ([[True,0]],[[1+0j,0]],np.array([[1,0]],dtype=object),[['1','0']],[[None,0]]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):pc.time_to_intercept(value,[[0,0]],[[0,0]],.7,5)

    def test_strided_readonly_and_no_mutation(self):
        arrays=[np.arange(12.).reshape(6,2)[::2],np.zeros((6,2))[::2],self.ball.copy(),self.targets[::-1],self.rates[::-1]]
        originals=[x.copy() for x in arrays]
        for x in arrays:x.setflags(write=False)
        r=pc.calculate_pitch_control(*arrays,self.model,True)
        for a,b in zip(arrays,originals):assert_array_equal(a,b)
        self.assertIs(r.targets,arrays[3])
        H=r.cumulative_hazards;S=pc.survival_function(H);hcopy=H.copy();scopy=S.copy()
        H.setflags(write=False);S.setflags(write=False)
        pc.integrate_control(H,S)
        assert_array_equal(H,hcopy);assert_array_equal(S,scopy)

    def test_logistic_known_values_time_origin_symmetry(self):
        sigma=math.pi/math.sqrt(3)
        f=pc.prob_arrival([[2]], [1], [0,1,2], sigma)
        assert_allclose(f[0,0],[1/(1+math.e),.5,math.e/(1+math.e)],atol=1e-15,rtol=1e-15)
        self.assertAlmostEqual(f[0,0,0]+f[0,0,2],1,places=15)
        self.assertGreater(pc.prob_arrival([[1]],[1],[0],.45)[0,0,0],f[0,0,0])
        self.assertGreater(pc.prob_arrival([[2]],[2],[1],sigma)[0,0,0],f[0,0,1])
        assert_array_equal(pc.prob_arrival([[1000],[0]],[0],[0,1000],.45)[:,0,:],[[0,.5],[.5,1]])
        self.assertGreater(pc.prob_arrival([[0],[0],[0]],[10],[0],.45).sum(),1)

    def test_direct_query_contract_and_invalid_arrival_inputs(self):
        for fn in (pc.prob_arrival,pc.cumulative_hazards):
            base=dict(time_to_intercept=np.ones((3,5)),ball_arrivals=np.zeros(5),relative_times=np.array([0.,1.,2.,3.]),arrival_time_sigma=.45)
            if fn is pc.cumulative_hazards:base['control_rates']=self.rates
            for name,bad in [('time_to_intercept',np.ones(3)),('time_to_intercept',np.ones((0,5))),
                    ('time_to_intercept',-np.ones((3,5))),('time_to_intercept',np.full((3,5),np.nan)),
                    ('ball_arrivals',np.zeros(1)),('ball_arrivals',np.zeros((5,1))),
                    ('ball_arrivals',-np.ones(5)),('ball_arrivals',np.full(5,np.inf)),
                    ('relative_times',[]),('relative_times',[1,0]),('relative_times',[0,0]),
                    ('relative_times',[-1,1]),('relative_times',[0,np.nan]),('relative_times',np.zeros((4,1))),
                    ('arrival_time_sigma',0),('arrival_time_sigma',True),('arrival_time_sigma',np.inf)]:
                with self.subTest(fn=fn.__name__,name=name,bad=repr(bad)):
                    args={**base,name:bad}
                    with self.assertRaises((ValueError,TypeError)):fn(**args)
            for times in ([.3],[.3,.7]):
                out=fn(**{**base,'relative_times':times})
                self.assertEqual(out.shape,(3,5,len(times)))
                self.assertEqual(out.dtype,np.float64)

    def test_hazard_axis_scaling_and_rate_contract(self):
        F=np.array([[[0,.5,1]],[[.2,.4,.8]]])
        assert_allclose(pc.cause_specific_hazards(F,[4.3,2])[:,0,:],[[0,2.15,4.3],[.4,.8,1.6]],atol=1e-15,rtol=0)
        F=np.linspace(0,1,3*5*4).reshape(3,5,4)
        h=pc.cause_specific_hazards(F,self.rates)
        for i in range(3):assert_allclose(h[i],F[i]*self.rates[i],atol=0,rtol=0)
        assert_array_equal(pc.cause_specific_hazards(F,[0,0,0]),np.zeros_like(F))
        for rates in (1,[[1],[2],[3]],[1],[-1,2,3],[np.nan,2,3],[np.inf,2,3],[True,2,3]):
            for fn,args in ((pc.cause_specific_hazards,(F,rates)),
                            (pc.cumulative_hazards,(np.ones((3,5)),np.zeros(5),[0,1],rates,.45))):
                with self.subTest(fn=fn.__name__,rates=rates):
                    with self.assertRaises((ValueError,TypeError)):fn(*args)
        for bad in (np.zeros((3,5)),np.zeros((0,5,4)),np.full((3,5,4),np.nan),
                    np.full((3,5,4),np.inf),-np.ones((3,5,4)),np.ones((3,5,4))*1.01):
            with self.assertRaises(ValueError):pc.cause_specific_hazards(bad,self.rates)

    def test_cumulative_analytical_example(self):
        u=np.array([0.,math.log(3),math.log(7)])
        H=pc.cumulative_hazards([[1]],[1],u,[2],math.pi/math.sqrt(3))
        assert_allclose(H[0,0],[0,2*math.log(2),2*math.log(4)],atol=2e-15,rtol=1e-15)

    def test_cumulative_independent_quad_derivative_bounds_and_convexity(self):
        cases=[(.7,0.,4.3,.45),(3.,.2,1.,.9),(.7,5.,8.6,.3),(12.,.5,.2,.45)]
        for tau,tb,rate,sigma in cases:
            with self.subTest(tau=tau,tb=tb):
                u=np.array([0,1e-8,.1,.5,1.,2.,5.])
                H=pc.cumulative_hazards([[tau]],[tb],u,[rate],sigma)[0,0]
                expected=np.array([quad(lambda v:scalar_h(v,tau,tb,rate,sigma),0,t,epsabs=1e-12,epsrel=1e-12)[0] for t in u])
                assert_allclose(H,expected,atol=1e-10,rtol=1e-10)
                self.assertTrue(np.all(H>=0));self.assertTrue(np.all(np.diff(H)>=0))
                self.assertTrue(np.all(H<=rate*u+1e-12))
                self.assertTrue(np.all(np.diff(np.diff(H)/np.diff(u))>=-1e-10))
                center=1.;eps=1e-5
                y=pc.cumulative_hazards([[tau]],[tb],[center-eps,center+eps],[rate],sigma)[0,0]
                assert_allclose((y[1]-y[0])/(2*eps),scalar_h(center,tau,tb,rate,sigma),atol=2e-9,rtol=2e-8)
                assert_array_equal(pc.cumulative_hazards([[tau]],[tb],u,[0],sigma),np.zeros((1,1,len(u))))

    def test_cumulative_trapezoid_refinement_and_sampling_invariance(self):
        errors=[]
        for step in (.2,.02):
            u=pc.init_time_grid(3,step)
            numerical=cumulative_trapezoid([scalar_h(t,1.2,.3,4.3,.45) for t in u],x=u,initial=0)
            H=pc.cumulative_hazards([[1.2]],[.3],u,[4.3],.45)[0,0]
            errors.append(abs(H-numerical).max())
        self.assertLess(errors[1],errors[0]/50)
        assert_array_equal(pc.cumulative_hazards([[1.2]],[.3],[0,1,3],[4.3],.45),
                           pc.cumulative_hazards([[1.2]],[.3],[0,.2,1,2,3],[4.3],.45)[:,:,[0,2,4]])

    def test_survival_constant_hazards_and_underflow(self):
        u=np.array([0.,.1,.3,1.,2.])
        H=np.array([2*u,u])[:,None,:]
        S=pc.survival_function(H)
        assert_allclose(S[0],np.exp(-3*u),atol=0,rtol=0)
        assert_allclose(S,np.exp(-H).prod(0),atol=1e-15,rtol=1e-15)
        assert_array_equal(S,pc.survival_function(H[::-1]))
        assert_array_equal(pc.survival_function(np.zeros((3,5,1))),np.ones((5,1)))
        assert_array_equal(pc.survival_function([[[1000.]]]),[[0.]])
        assert_allclose(pc.survival_function([[[2.,3.]]]),np.exp(-np.array([[2.,3.]])),atol=0,rtol=0)

    def test_survival_rejects_external_invalid_H(self):
        for H in (np.zeros((3,4)),np.zeros((0,2,3)),[[[-1,1]]],[[[1,0]]],[[[0,np.nan]]],[[[0,np.inf]]]):
            with self.assertRaises(ValueError):pc.survival_function(H)

    def test_exact_constant_hazard_integration_nonuniform_multiple_targets(self):
        u=np.array([0,.02,.3,.9,2.])
        rates=np.array([[2.,.4],[1.,.6]])
        H=rates[:,:,None]*u
        S=np.exp(-rates.sum(0)[:,None]*u)
        p=pc.integrate_control(H,S)
        expected=rates/rates.sum(0)*(1-np.exp(-rates.sum(0)*2))
        assert_allclose(p,expected,atol=2e-16,rtol=1e-15)
        self.assert_mass(p,S[:,-1])

    def test_piecewise_constant_independent_interval_solution(self):
        # Target-specific integrated hazards with varying player proportions.
        increments=np.array([[[0.,.4,.8],[.1,0.,1.]],[[0.,.6,.2],[.3,.5,0.]]])
        H=np.concatenate((np.zeros((2,2,1)),np.cumsum(increments,axis=-1)),axis=-1)
        expected=np.zeros((2,2))
        for g in range(2):
            alive=1.
            for k in range(3):
                total=math.fsum(increments[:,g,k])
                if total:
                    mass=alive*(-math.expm1(-total))
                    for j in range(2):expected[j,g]+=mass*increments[j,g,k]/total
                    alive*=math.exp(-total)
        p=pc.integrate_control(H,np.exp(-H.sum(0)))
        assert_allclose(p,expected,atol=2e-16,rtol=1e-15)
        self.assert_mass(p,np.exp(-H[:,:,-1].sum(0)))

    def test_proportional_single_zero_tiny_and_large_hazards(self):
        for n in (1,5):
            for size in (0.,1e-15,1e-12,.01,1.,1000.):
                with self.subTest(n=n,size=size):
                    H=np.broadcast_to([0.,0.,size,2*size],(n,2,4)).copy()
                    S=np.exp(-H.sum(0));p=pc.integrate_control(H,S)
                    expected=np.full(p.shape,-math.expm1(-2*n*size)/n)
                    assert_allclose(p,expected,atol=1e-30,rtol=1e-12)
                    self.assert_mass(p,S[:,-1])
        H=np.array([[[0.,1.,3.]],[[0.,0.,0.]]]);S=np.exp(-H.sum(0))
        assert_array_equal(pc.integrate_control(H,S)[1],np.zeros(1))

    def test_primary_and_trapezoid_crowded_constant_hazards(self):
        errors=[]
        for dt in (.05,.005,.0005):
            u=pc.init_time_grid(1,dt);h=np.full((10,1,len(u)),4.3)
            H=h*u;S=np.exp(-43*u)[None,:]
            exact=-math.expm1(-43)/10
            p=pc.integrate_control(H,S)
            assert_allclose(p,exact,atol=1e-15,rtol=1e-14);self.assert_mass(p,S[:,-1])
            trap=pc.integrate_control_trapezoidal(h,S,u)
            errors.append(abs(trap.sum()-10*exact))
            if dt==.05:
                self.assertGreater(trap.sum(),1)
                first=pc.integrate_control(H[:,:,:2],S[:,:2]).sum()
                assert_allclose(first,1-math.exp(-43*.05),atol=1e-15,rtol=1e-15)
        self.assertLess(errors[1],errors[0]);self.assertLess(errors[2],errors[1])

    def test_integrators_invalid_shapes_domains_and_consistency(self):
        H=np.broadcast_to([0.,.1,.2,.3],(3,5,4)).copy();S=np.exp(-H.sum(0));h=np.ones_like(H);u=np.arange(4.)
        cases=[(np.zeros((3,5)),S),(H[:,:,:1],S[:,:1]),(H+1,S),
               (H,np.ones((1,4))),(H,S.T),(H,np.full((5,4),np.nan)),
               (H,np.full((5,4),np.inf)),(H,-np.ones((5,4))),
               (H,np.ones((5,4))*1.1),(H,np.ones((5,4))),
               (H,np.tile([1,.3,.4,.2],(5,1)))]
        for a,b in cases:
            with self.subTest(a=a.shape,b=b.shape):
                with self.assertRaises(ValueError):pc.integrate_control(a,b)
        # Tiny external negative increments are rejected, not clipped.
        with self.assertRaises(ValueError):pc.integrate_control([[[0,1,1-1e-15]]],[[1,math.exp(-1),math.exp(-1)]])
        for hh,ss,tt in [(h,S,[0,1]),(h,S,[1,2,3,4]),(h,S,[0,1,1,2]),(h,S,[0,1,3,2]),
                          (h[:,:,:1],S[:,:1],[0]),(h,S[0:1],u),(h,np.full_like(S,np.nan),u),
                          (h,np.tile([1,.2,.3,.1],(5,1)),u),(-h,S,u),
                          (np.full_like(h,np.inf),S,u),(h,np.full_like(S,.5),u)]:
            with self.subTest(h=hh.shape,S=ss.shape,t=tt):
                with self.assertRaises(ValueError):pc.integrate_control_trapezoidal(hh,ss,tt)
        # The reference accepts arbitrary nonnegative, nonmonotone hazards.
        self.assertTrue(np.isfinite(pc.integrate_control_trapezoidal([[[1,0,2]]],[[1,.8,.5]],[0,1,2])).all())

    def test_integrator_consistency_tolerance_and_tail_underflow(self):
        H=np.array([[[0.,.2,1000.]]]);S=np.exp(-H.sum(0))
        nearby=S.copy();nearby[0,1]+=1e-13
        pc.integrate_control(H,nearby)
        wrong=S.copy();wrong[0,1]+=1e-8
        with self.assertRaisesRegex(ValueError,'agree'):pc.integrate_control(H,wrong)

    def test_nonproportional_quadrature_and_refinement(self):
        for tau,rates,tb,sigma,U in [([.7,1.4],[4.3,4.3],0,.45,10),
                ([1,1.001,1.4],[2,7,.5],.6,.45,3),([4,8],[4.3,.2],0,.45,5),
                ([8,12],[.3,4.3],.2,.9,5),([.7,.73,1],[4.3,8.6,2],0,.02,3)]:
            with self.subTest(tau=tau):
                q,res,err=oracle(np.array(tau),tb,np.array(rates),sigma,U)
                self.assertLess(err,1e-9);assert_allclose(q.sum()+res,1,atol=1e-10,rtol=0)
                errors=[]
                for step in (.05,.01):
                    u=pc.init_time_grid(U,step);H=pc.cumulative_hazards(np.array(tau)[:,None],[tb],u,rates,sigma)
                    S=pc.survival_function(H);p=pc.integrate_control(H,S)
                    self.assert_mass(p,S[:,-1]);errors.append(abs(p[:,0]-q).max())
                self.assertLess(errors[1],errors[0]/10)

    @unittest.expectedFailure
    def test_known_default_parameters_accuracy_limit_crowded_competition(self):
        """Ordinary sigma/rates: deterministic synthetic error ~= .001159."""
        rng=np.random.default_rng(20261214)
        for _ in range(33):
            tau=.7+rng.uniform(0,2,22);tb=float(rng.uniform(.2,1.8))
        rates=np.full(22,self.model.attackers_control_rate)
        u=pc.init_time_grid(self.model.integration_horizon,self.model.integration_step)
        q,_,_=oracle(tau,tb,rates,self.model.arrival_time_sigma,self.model.integration_horizon)
        H=pc.cumulative_hazards(tau[:,None],[tb],u,rates,self.model.arrival_time_sigma)
        assert_allclose(pc.integrate_control(H,pc.survival_function(H))[:,0],q,atol=1e-3,rtol=0)

    @unittest.expectedFailure
    def test_known_default_step_accuracy_limit_fast_transitions(self):
        """Unfixed allocation accuracy: sigma=.02, dt=.05 errs by .004198."""
        tau=np.array([.7,.73,1.]);rates=np.array([4.3,8.6,2.]);u=pc.init_time_grid(3,.05)
        q,_,_=oracle(tau,0.,rates,.02,3.)
        H=pc.cumulative_hazards(tau[:,None],[0],u,rates,.02)
        assert_allclose(pc.integrate_control(H,pc.survival_function(H))[:,0],q,atol=1e-3,rtol=0)

    @unittest.expectedFailure
    def test_known_softplus_subtraction_precision_limit(self):
        """Unphysical but finite Tb=1e16: H(1) should equal integral h ~= 1."""
        H=pc.cumulative_hazards([[0]],[1e16],[0,1],[1],.45)
        expected=quad(lambda u:scalar_h(u,0,1e16,1,.45),0,1,epsabs=1e-12)[0]
        assert_allclose(H[0,0,-1],expected,atol=1e-10,rtol=0)

    def test_wrapper_independent_quad_retention_shapes_and_rates(self):
        model=replace(self.model,reaction_time=.3,max_speed=6,ball_speed=12,arrival_time_sigma=.6,
                      integration_horizon=4,integration_step=.005)
        r=self.evaluate(model=model,store_cumulative_hazards=True)
        self.assertEqual(r.individual_control.shape,(3,5));self.assertEqual(r.residual.shape,(5,))
        self.assertEqual(r.cumulative_hazards.shape,(3,5,801));self.assertEqual(r.individual_control.dtype,np.float64)
        assert_array_equal(r.targets,self.targets);self.assertIsNone(r.residual.base)
        for g,target in enumerate(self.targets):
            tau=np.array([.3+math.hypot(*(target-(x+.3*v)))/6 for x,v in zip(self.x,self.v)])
            tb=math.hypot(*(target-self.ball))/12
            q,res,_=oracle(tau,tb,self.rates,.6,4)
            assert_allclose(r.individual_control[:,g],q,atol=2e-6,rtol=0)
            assert_allclose(r.residual[g],res,atol=1e-13,rtol=1e-12)
            expected=np.array([quad(lambda u:scalar_h(u,t,tb,rate,.6),0,4,epsabs=1e-12)[0] for t,rate in zip(tau,self.rates)])
            assert_allclose(r.cumulative_hazards[:,g,-1],expected,atol=1e-10,rtol=1e-10)
        plain=self.evaluate(model=model)
        assert_array_equal(r.individual_control,plain.individual_control);assert_array_equal(r.residual,plain.residual)
        self.assertIsNone(plain.cumulative_hazards)
        prior=r.individual_control.copy();self.evaluate(model=replace(model,integration_step=.05))
        assert_array_equal(r.individual_control,prior)
        self.assert_mass(r.individual_control,r.residual)
        home=np.array([True,False,True])
        assert_allclose(r.individual_control[home].sum(0)+r.individual_control[~home].sum(0)+r.residual,1,atol=1e-12,rtol=0)

    def test_wrapper_singletons_zero_rates_and_parameter_effect(self):
        r=pc.calculate_pitch_control([[0,0]],[[0,0]],[0,0],[[0,0]],[0],self.model,True)
        assert_array_equal(r.individual_control,[[0.]]);assert_array_equal(r.residual,[1.])
        self.assertEqual(r.cumulative_hazards.shape,(1,1,201))
        coarse=self.evaluate();fine=self.evaluate(model=replace(self.model,integration_step=.01))
        self.assertGreater(abs(coarse.individual_control-fine.individual_control).max(),1e-8)
        high=self.evaluate(control_rates=self.rates*2)
        self.assertFalse(np.array_equal(high.individual_control,coarse.individual_control))
        for kw in ({'model':None},{'store_cumulative_hazards':1},{'control_rates':[1]},
                   {'positions':np.zeros((1,2))},{'ball_position':np.zeros((5,2))}):
            with self.assertRaises((ValueError,TypeError)):self.evaluate(**kw)

    def test_whole_pipeline_promotion_matches_represented_float64_inputs(self):
        for dtype in (np.int32,np.float32):
            arrays=[a.astype(dtype) for a in (self.x,self.v,self.ball,self.targets,self.rates)]
            reference=pc.calculate_pitch_control(*[a.astype(np.float64) for a in arrays],self.model,True)
            result=pc.calculate_pitch_control(*arrays,self.model,True)
            for name in ('individual_control','residual','targets','cumulative_hazards'):
                value=getattr(result,name)
                self.assertEqual(value.dtype,np.float64)
                assert_array_equal(value,getattr(reference,name))
        tau=np.array([[1,2],[3,4]],dtype=np.int16);tb=np.array([0,1],dtype=np.int16)
        times=np.array([0,1,2],dtype=np.int16);rates=np.array([1,2],dtype=np.int16)
        F=pc.prob_arrival(tau,tb,times,.45)
        H=pc.cumulative_hazards(tau,tb,times,rates,.45)
        for value in (F,H,pc.cause_specific_hazards(F.astype(np.float32),rates),
                      pc.survival_function(H.astype(np.float32)),
                      pc.integrate_control(np.zeros((2,2,3),dtype=np.int16),np.ones((2,3),dtype=np.int16)),
                      pc.integrate_control_trapezoidal(np.zeros((2,2,3),dtype=np.int16),np.ones((2,3),dtype=np.int16),times)):
            self.assertEqual(value.dtype,np.float64)

    def test_all_public_array_arguments_reject_invalid_categories(self):
        tau=np.ones((3,5));tb=np.zeros(5);u=np.arange(4.)
        H=np.broadcast_to([0.,.1,.2,.3],(3,5,4)).copy();S=np.exp(-H.sum(0))
        cases=[(pc.time_to_intercept,dict(positions=self.x,velocities=self.v,targets=self.targets,reaction_time=.7,max_speed=5)),
            (pc.ball_arrival_times,dict(ball_position=self.ball,targets=self.targets,ball_speed=15)),
            (pc.prob_arrival,dict(time_to_intercept=tau,ball_arrivals=tb,relative_times=u,arrival_time_sigma=.45)),
            (pc.cause_specific_hazards,dict(arrival_probabilities=np.ones((3,5,4))*.5,control_rates=self.rates)),
            (pc.cumulative_hazards,dict(time_to_intercept=tau,ball_arrivals=tb,relative_times=u,control_rates=self.rates,arrival_time_sigma=.45)),
            (pc.survival_function,dict(cumulative_hazards=H)),
            (pc.integrate_control,dict(cumulative_hazards=H,survival=S)),
            (pc.integrate_control_trapezoidal,dict(hazards=np.ones_like(H),survival=S,relative_times=u)),
            (pc.calculate_pitch_control,dict(positions=self.x,velocities=self.v,ball_position=self.ball,targets=self.targets,control_rates=self.rates,model=self.model))]
        for fn,args in cases:
            for name,value in args.items():
                if not isinstance(value,np.ndarray):continue
                bads=[np.full(value.shape,x) for x in (np.nan,np.inf,-np.inf)]
                bads += [value.astype(t) for t in (bool,complex,object,str)]
                bads += [value[:0],np.ma.array(value,mask=np.ones(value.shape,dtype=bool))]
                for bad in bads:
                    with self.subTest(fn=fn.__name__,argument=name,dtype=bad.dtype,shape=bad.shape):
                        with self.assertRaises((ValueError,TypeError)):fn(**{**args,name:bad})

    def test_end_to_end_translation_rotation_and_permutations(self):
        baseline=self.evaluate();shift=np.array([12.,-7.])
        moved=self.evaluate(positions=self.x+shift,ball_position=self.ball+shift,targets=self.targets+shift)
        rotated=self.evaluate(positions=-self.x,velocities=-self.v,ball_position=-self.ball,targets=-self.targets)
        assert_allclose(moved.individual_control,baseline.individual_control,atol=2e-15,rtol=1e-14)
        assert_array_equal(rotated.individual_control,baseline.individual_control)
        rng=np.random.default_rng(20261214);pi=rng.permutation(3);gi=rng.permutation(5)
        perm=self.evaluate(positions=self.x[pi],velocities=self.v[pi],control_rates=self.rates[pi],targets=self.targets[gi])
        assert_allclose(perm.individual_control,baseline.individual_control[pi][:,gi],atol=2e-16,rtol=1e-14)
        assert_allclose(perm.residual,baseline.residual[gi],atol=1e-15,rtol=1e-14)

    def test_earlier_arrival_and_higher_own_rate_help(self):
        def calc(tau,rates):
            u=pc.init_time_grid(5,.001);H=pc.cumulative_hazards(np.array(tau)[:,None],[0],u,rates,.45)
            return pc.integrate_control(H,pc.survival_function(H))[0,0]
        self.assertGreater(calc([.7,1.4],[4.3,4.3]),calc([1.,1.4],[4.3,4.3]))
        self.assertGreater(calc([.7,1.4],[8.6,4.3]),calc([.7,1.4],[4.3,4.3]))

    def test_delayed_arrival_horizon_residual_remains_explicit(self):
        # One stationary player 60 m away: tau=12.7, ball already at target.
        previous=None
        for U in (5.,10.,15.,20.):
            r=pc.calculate_pitch_control([[60,0]],[[0,0]],[0,0],[[0,0]],[4.3],replace(self.model,integration_horizon=U))
            self.assert_mass(r.individual_control,r.residual)
            if previous is not None:
                self.assertGreaterEqual((r.individual_control-previous.individual_control).min(),-1e-15)
                assert_allclose((r.individual_control-previous.individual_control).sum(0),previous.residual-r.residual,atol=1e-15,rtol=0)
            if U==10:self.assertGreater(r.residual[0],.999)
            previous=r
        self.assertLess(previous.residual[0],1e-10)

    def test_fixed_hazard_reduced_roster_readiness(self):
        baseline=self.evaluate(store_cumulative_hazards=True);home=np.array([True,True,False])
        for remove in (0,1):
            keep=np.arange(3)!=remove
            reduced=self.evaluate(positions=self.x[keep],velocities=self.v[keep],control_rates=self.rates[keep],store_cumulative_hazards=True)
            H=baseline.cumulative_hazards[keep];S=pc.survival_function(H)
            assert_array_equal(H,reduced.cumulative_hazards)
            p=pc.integrate_control(H,S);assert_array_equal(p,reduced.individual_control)
            self.assertTrue(np.all(S>=pc.survival_function(baseline.cumulative_hazards)-1e-15))
            self.assertTrue(np.all(p>=baseline.individual_control[keep]-1e-15))
            c=baseline.individual_control[home].sum(0)-p[home[keep]].sum(0)
            self.assertTrue(np.all(c>=-1e-12));self.assertTrue(np.all(c<=baseline.individual_control[remove]+1e-12))
            self.assert_mass(p,reduced.residual)
        def critical(backup):
            x=np.array([[0.,0.],[backup,0.],[5.,0.]])
            b=pc.calculate_pitch_control(x,np.zeros_like(x),[0,0],[[0,0]],[4.3]*3,self.model)
            r=pc.calculate_pitch_control(x[1:],np.zeros((2,2)),[0,0],[[0,0]],[4.3]*2,self.model)
            return (b.individual_control[:2].sum()-r.individual_control[0].sum())
        self.assertLess(critical(0),critical(30))

    def test_finite_overflow_fails_clearly_without_warning_nan(self):
        cases=[lambda:pc.time_to_intercept([[1e308,0]],[[0,0]],[[0,0]],.7,5),
               lambda:pc.ball_arrival_times([1e308,0],[[0,0]],15),
               lambda:pc.cumulative_hazards([[0]],[1],[0,1],[1],1e-320),
               lambda:pc.prob_arrival([[0]],[1],[0,1],1e-320),
               lambda:pc.survival_function(np.full((2,1,1),1e308))]
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            for fn in cases:
                with self.assertRaises(FloatingPointError):fn()

    def test_no_provider_or_plot_import_and_optimized_guards(self):
        code='''
import sys
from src.models.pitch_control import PitchControlModel, time_to_intercept
for name in ('polars','src.data.snapshots','matplotlib.pyplot','src.visualization.pitch'):
    if name in sys.modules: raise RuntimeError(name)
for fn in (lambda: PitchControlModel(max_speed=0), lambda: time_to_intercept([[0,0]], [0,0], [[0,0]], .7,5)):
    try: fn()
    except (TypeError,ValueError): pass
    else: raise RuntimeError('production guard disabled')
'''
        p=subprocess.run([sys.executable,'-B','-O','-c',code],capture_output=True,text=True)
        self.assertEqual(p.returncode,0,p.stderr)

    def test_coord_norm_idempotence_guard_and_no_mutation(self):
        # Extract only the existing normalization function; do not import plotting.
        from types import SimpleNamespace
        source=Path('src/visualization/pitch.py').read_text()
        node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='coord_norm')
        def copy_with(obj,**kw):return SimpleNamespace(**{**vars(obj),**kw})
        ns={'replace':copy_with,'MatchSnapshot':object}
        exec(compile(ast.Module(body=[node],type_ignores=[]),'coord_norm','exec'),ns)
        for direction in (1,-1):
            s=SimpleNamespace(positions=self.x.copy(),velocities=self.v.copy(),ball_position=self.ball.copy(),home_attacking_direction=direction)
            original=s.positions.copy();norm=ns['coord_norm'](s)
            self.assertIs(ns['coord_norm'](norm),norm)
            assert_array_equal(norm.positions,direction*self.x)
            assert_array_equal(norm.velocities,direction*self.v)
            assert_array_equal(norm.ball_position,direction*self.ball)
            assert_array_equal(s.positions,original)
        with self.assertRaises(ValueError):ns['coord_norm'](SimpleNamespace(home_attacking_direction=None))


if __name__=='__main__':
    unittest.main()
