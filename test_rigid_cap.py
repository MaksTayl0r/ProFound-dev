"""Six-DOF regression tests using the illustrative clay profile."""
import unittest
import numpy as np

if __package__:
    from . import rigid_cap as cap
    from .group_settlement import GroupPile
    from .test_group_optimisation import SOIL, RATES
    from .group_optimisation import optimise_group
else:
    import rigid_cap as cap
    from group_settlement import GroupPile
    from test_group_optimisation import SOIL, RATES
    from group_optimisation import optimise_group


XY = [(-1,-1),(1,-1),(1,1),(-1,1)]
PILES = [GroupPile(x,y,6,.45,33000) for x,y in XY]
PARAMS = dict(g_surface_mpa=17.7, poisson=.2, g_gradient_mpa_per_m=2.4)


class SixTests(unittest.TestCase):
    def test_randolph_factors(self):
        from types import SimpleNamespace
        f = cap.interaction
        self.assertAlmostEqual(f.corrected(1/3), 1/3)
        self.assertAlmostEqual(f.corrected(4/3), 2/3)
        d = 0.45
        ei = 33000*1000*np.pi*d**4/64
        profile = (20.,0.,.2)
        lc, scale = f.critical(PILES[0],ei,*profile)
        self.assertAlmostEqual(lc,d*(33000/23)**(2/7))
        self.assertAlmostEqual(scale,0.2*d*(33000/23)**(1/7))
        ref = np.array([[2.,-.5],[-.5,1.]])
        system = SimpleNamespace(head=np.linalg.inv(ref),ei=ei,h=2)
        mat = f.mutual(PILES[:2],[system,system],profile)
        np.testing.assert_allclose(mat,mat.T)
        for offset,alpha in [(0,scale),(2,scale/2)]:
            expected = ref*np.array([[alpha,alpha**2],[alpha**2,alpha**3]])
            np.testing.assert_allclose(mat[offset:offset+2,4+offset:6+offset],expected)

    def test_interaction_compatibility(self):
        for kind in ("fixed","pinned"):
            params = dict(PARAMS,head_connection=kind,hx_kn=3.,hy_kn=-2.,moment_z_knm=1.)
            off = cap.solve_rigid_cap(PILES,SOIL,40,**params)
            on = cap.solve_rigid_cap(PILES,SOIL,40,lateral_interaction=True,**params)
            for a,b in zip(off,on):
                self.assertGreater(b.movement_mm,a.movement_mm)
                self.assertLess(max(map(abs,b.residual)),1e-6)
                if kind=="pinned":
                    np.testing.assert_allclose(a.reactions_kn,b.reactions_kn,atol=1e-8)

    def test_torsion(self):
        for v in cap.solve_rigid_cap(PILES, SOIL, 40, moment_z_knm=8, **PARAMS):
            self.assertGreater(v.rotation_rad[2], 0)
            np.testing.assert_allclose(v.translation_mm[:2], 0., atol=1e-8)
            for (x,y), (fx,fy,n,mx,my), (u,w,z) in zip(XY,v.actions,v.head_mm):
                np.testing.assert_allclose([fx,fy,n,mx,my], [-y,x,10,0,0], atol=1e-7)
                self.assertAlmostEqual(u, -1000*y*v.rotation_rad[2])
                self.assertAlmostEqual(w, 1000*x*v.rotation_rad[2])

    def test_fixed_transfer_and_equilibrium(self):
        for kind in ("fixed", "pinned"):
            for v in cap.solve_rigid_cap(PILES, SOIL, 40, hx_kn=3, hy_kn=-4, moment_x_knm=5,
                    moment_y_knm=-2, moment_z_knm=1, head_connection=kind, **PARAMS):
                fx,fy,q,mx,my = np.array(v.actions).T
                x,y = np.array(XY).T
                actual = [sum(fx),sum(fy),sum(q),y@q+sum(mx),-x@q+sum(my),x@fy-y@fx]
                np.testing.assert_allclose(actual,[3,-4,40,5,-2,1],atol=1e-7,rtol=0)
                self.assertEqual(bool(np.max(abs(mx))+np.max(abs(my)) > 1e-5),kind=="fixed")

    def test_alp_replay(self):
        m = cap.models
        general, materials, water, profiles = cap.axial._alp_profiles(
            cap.axial.SoilProfile.from_dict(SOIL), cap.axial.GroundwaterData(), "C30/37", .8, {})
        _, profile, design = profiles[1]
        for kind in ("pinned","fixed"):
            v = next(t for t in cap.solve_rigid_cap(PILES,SOIL,40,hx_kn=16,
                head_connection=kind,**PARAMS) if t.direction==1 and t.condition=="drained")
            fx,fy,n,mx,my = v.actions[0]
            case = m.AnalysisInput(general=general,materials=materials,soil=profile,groundwater=water,
                pile=m.PileData(head_level_m=0,toe_level_m=-6,diameter_m=.45),
                loads=(m.LoadData(level_m=0,lateral_force_kn=fx,moment_kn_m=my),),
                restraints=(),vertical_loads=m.VerticalLoadData(axial_force_kn=n,self_weight_factor=1.),
                axial_design=design,rc_design=m.RCDesignData(enabled=False))
            replay = cap.analysis._analyze_core(case,direction=1).result.nodes
            self.assertAlmostEqual(replay.displacement_m[0]*1000,v.head_mm[0][0],places=5)
            if kind=="fixed":
                self.assertAlmostEqual(replay.rotation_rad[0],v.rotation_rad[1],places=7)
            np.testing.assert_allclose(abs(replay.moment_below_kn_m[:-1]),
                v.reports[0].nodes.moment_below_kn_m[:-1],atol=1e-4)

    def test_group(self):
        r=optimise_group(XY,40,2,{.45:6},SOIL,RATES,min_depth_m=6,
            allow_omissions=False,head_connection="fixed",moment_z_knm=3,
            design_moment_z_knm=5,design_load_kn=48,**PARAMS)
        self.assertIsNotNone(r.best)
        for cases, torque in [(r.best.service_lateral,3),(r.best.design_lateral,5)]:
            self.assertEqual(len(cases),4)
            for v in cases:
                self.assertAlmostEqual(sum(x*b-y*a for (x,y),(a,b,*_) in zip(XY,v.actions)),torque)


if __name__ == "__main__":
    unittest.main()
