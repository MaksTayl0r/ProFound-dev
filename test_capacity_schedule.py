"""Check the collapse schedule against ALP springs and an independent LP."""
import unittest
import numpy as np
from scipy.optimize import linprog

if __package__:
    from . import axial
    from ._alp import soil, mesh, models
    from .test_group_optimisation import SOIL, RATES
    from .group_optimisation import optimise_group
else:
    import axial
    from _alp import soil, mesh, models
    from test_group_optimisation import SOIL, RATES
    from group_optimisation import optimise_group


class ScheduleTests(unittest.TestCase):
    def test_full_schedule(self):
        ground = axial.SoilProfile.from_dict(SOIL)
        schedule = axial.capacity_schedule({.45:18,.6:20}, [0], ground)
        self.assertEqual(len(schedule.rows),152)
        general, _, water, states = axial._alp_profiles(ground, axial.GroundwaterData(), "C30/37", .8, {})
        for row in schedule.rows:
            p = models.PileData(head_level_m=0.,toe_level_m=row.toe_level_m,diameter_m=row.diameter_m)
            for (_,profile,_),limit in zip(states,(row.undrained_lateral,row.drained_lateral)):
                grid = mesh.generate_pile_mesh(p,profile,water,max_spacing_m=.25,max_nodes=general.max_nodes)
                springs = soil.generate_soil_springs(grid,p,profile,water,soil_stiffness_factor=.8)
                caps = springs.plastic_limit_kn
                # Maximise head force with zero overturning and signed soil reactions.
                lp = linprog(-np.ones(len(caps)),A_eq=[grid.depths_m],b_eq=[0],
                             bounds=list(zip(-caps,caps)),method="highs")
                self.assertTrue(lp.success)
                self.assertAlmostEqual(limit.free_kn,-lp.fun,places=7)
                self.assertTrue(limit.permits(limit.free_kn,0))
                self.assertFalse(limit.permits(limit.free_kn+.001,0))
                self.assertTrue(limit.permits(sum(caps),0,0,grid.depths_m@caps))
        small,large = [r for r in schedule.rows if r.depth_m==2]
        self.assertNotAlmostEqual(small.lateral_capacity_kn,large.lateral_capacity_kn*.75)

    def test_reuse_and_filter(self):
        args = ({.45:6},[0],SOIL)
        s = axial.capacity_schedule(*args)
        t = axial.capacity_schedule(*args)
        self.assertIs(s.rows[-1].drained_lateral,t.rows[-1].drained_lateral)
        other = axial.capacity_schedule(*args,groundwater={"water_level_m":-3})
        self.assertNotEqual(other.rows[-1].lateral_capacity_kn,s.rows[-1].lateral_capacity_kn)
        result = optimise_group([(0,0)],10,1,{.45:6},SOIL,RATES,g_surface_mpa=20,
            poisson=.2,allow_rotation=False,hx_kn=1e5)
        self.assertEqual(result.status,"infeasible")
        self.assertEqual(result.layouts_checked,0)


if __name__ == "__main__":
    unittest.main()
