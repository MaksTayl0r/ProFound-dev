"""Precomputed EC2 and Orr section schedule regression checks."""
import unittest
from dataclasses import replace
from unittest.mock import patch
import numpy as np
if __package__:
    from . import structural_schedule as st, axial
    from .test_group_optimisation import SOIL, RATES
else:
    import structural_schedule as st, axial
    from test_group_optimisation import SOIL, RATES


class StructuralTests(unittest.TestCase):
    def test_catalogue(self):
        for d,count in ((.3,0),(.45,67),(.6,553),(.75,822),(.9,946)):
            schedule = st.structural_schedule([d])[d]
            self.assertEqual(len(schedule.configurations),count)
            self.assertTrue(np.isfinite(schedule.plain_surface).all())
            for layout in schedule.layouts:
                trial = layout.trial
                _,mat = st.rc._section_and_material(trial)
                for env in layout.envelopes:
                    case=replace(trial,rc_design=replace(trial.rc_design,shear_spacing_mm=env.pitch_mm))
                    lo,hi=env.axial_range_kn
                    n=np.array([lo*.7,-.001,0.,hi*.1,hi*.45,hi*.83,hi])
                    v,m=env.limits(n)
                    direct=[st.rc._shear_capacity_at(case,mat,layout.geometry,q)[0] for q in n]
                    np.testing.assert_allclose(v,direct,rtol=1e-11,atol=1e-8)
                    self.assertTrue(np.isfinite(m).all())
                    self.assertTrue(env.check(n[3],-v[3],-m[3]).passed)
                    self.assertFalse(env.check(n[3],v[3]+.001,0).passed)
                    self.assertFalse(env.check(n[3],0,m[3]+.001).passed)
                    self.assertFalse(env.check(hi+1,0,0).passed)

    def test_against_fibre_solver(self):
        for layout in st.structural_schedule([.45])[.45].layouts[::7]:
            sec,mat=st.rc._section_and_material(layout.trial)
            env=layout.envelopes[0]
            lo,hi=env.axial_range_kn
            loads=np.array([.5*lo,0.,.247*hi,.92*hi])
            values=[]
            for angle in (90,90+180/layout.key[0]):
                rotated=st.rc.Section(shape="circle",diameter=sec.diameter,bars=sec.bars.tolist(),
                            resolution=layout.trial.rc_design.resolution,neutral_axis_deg=angle)
                calc=st.rc.Calculator(rotated,mat,"parabola")
                values.append([calc.at_axial(q*1000/calc.n_scale,1,max_starts=2)[0][1]*
                               calc.m_scale/1e6 for q in loads])
            np.testing.assert_allclose(env.limits(loads)[1],np.min(values,axis=0),atol=1e-5,rtol=0)

    def test_reinforced_search_uses_schedule(self):
        schedule = st.structural_schedule([.45])[.45]
        with patch.object(st.rc.Calculator,"at_axial",side_effect=AssertionError), \
             patch.object(st.rc,"_shear_capacity_at",side_effect=AssertionError):
            result=st.cages.design_diameters({.45:12},axial.LoadCase(50,60,0),SOIL,
                                            required_depth_m=12,rates=RATES)[.45]
        self.assertEqual(result.status,"reinforced")
        cage=result.cage
        self.assertIn((cage.bar_count,cage.bar_mm,cage.link_mm,cage.pitch_mm),schedule.configurations)
        self.assertLessEqual(max(cage.nm_utilisation,cage.shear_utilisation),1)
        self.assertIs(schedule,st.structural_schedule([.45])[.45])


if __name__=="__main__":
    unittest.main()
