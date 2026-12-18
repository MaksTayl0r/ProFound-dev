"""Small independent enumeration for the optional-position group search."""
import itertools
import math
import unittest

if __package__:
    from . import axial, cages, group_optimisation, group_settlement
else:
    import axial, cages, group_optimisation, group_settlement


LAYOUT = [(0, 0), (2, 0), (4, 0)]
DEPTHS = {0.45: 6, 0.60: 5}
RATES = cages.PileRates(150, 1200, {0.45: 60, 0.60: 75}, {0.45: 0.1, 0.60: 0.15})
ELASTIC = dict(allow_rotation=False, g_surface_mpa=17.7, poisson=0.2, g_gradient_mpa_per_m=2.4)
SOIL = dict(layers=[dict(
    name="Clay", top_level_m=0, bottom_level_m=-50, undrained_shear_strength_at_top_kpa=59,
    undrained_shear_strength_gradient_kpa_per_m=7.95, lateral_modulus_mpa=59,
    friction_angle_deg=0, unit_weight_kn_m3=20, effective_friction_angle_deg=25,
    earth_pressure_k=0.7, interface_friction_angle_deg=20, drained_lateral_modulus_mpa=40,
)])


def search(limit, **kwargs):
    return group_optimisation.optimise_group(
        LAYOUT, 22, limit, DEPTHS, SOIL, RATES, design_load_kn=30,
        min_depth_m=4.5, **ELASTIC, **kwargs,
    )


class GroupTests(unittest.TestCase):
    def test_bounded_reaction_targets(self):
        if __package__:
            from .reaction_search import reaction_targets
        else:
            from reaction_search import reaction_targets
        layout = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
        targets = list(reaction_targets(layout, 100, 8, -4, 35, True, True, 100))
        self.assertGreater(len(targets), 1)
        for subset, q in targets:
            self.assertTrue(all(0 <= load <= 35 for load in q))
            self.assertAlmostEqual(sum(q), 100)
            self.assertAlmostEqual(sum(layout[i][1]*v for i, v in zip(subset, q)), 8)
            self.assertAlmostEqual(sum(-layout[i][0]*v for i, v in zip(subset, q)), -4)
        self.assertFalse(list(reaction_targets(layout, 100, 150, 0, 35, True, True, 100)))

    def test_stiffer_alternative(self):
        # With one support the load cannot redistribute. A tight settlement
        # limit requires moving away from the cheapest adequate schedule row.
        def solve(limit):
            return group_optimisation.optimise_group(
                [(0, 0)], 10, limit, {0.45: 8, 0.60: 8}, SOIL, RATES,
                **ELASTIC, max_layouts=15, method="reaction")
        loose = solve(1).best
        tight = solve(0.85 * loose.settlement.max_settlement_mm).best
        self.assertLessEqual(tight.settlement.max_settlement_mm, 0.85 * loose.settlement.max_settlement_mm)
        self.assertGreater(tight.total_cost, loose.total_cost)

    def test_horizontal_compatibility(self):
        if __package__:
            from . import group_lateral as gl
        else:
            import group_lateral as gl
        piles = [group_settlement.GroupPile(x, 0, 6, d, 32000)
                 for x, d in [(-1, 0.45), (1, 0.60)]]
        cases = gl.lateral_cap(piles, [10, 10], SOIL, -3, 4)
        self.assertEqual(len(cases), 4)
        for case in cases:
            self.assertAlmostEqual(sum(case.fx_kn), -3, places=6)
            self.assertAlmostEqual(sum(case.fy_kn), 4, places=6)
            self.assertAlmostEqual(case.required_mz_knm, case.fy_kn[1]-case.fy_kn[0])
            self.assertGreater(case.fy_kn[1], case.fy_kn[0])
            self.assertAlmostEqual(case.ux_mm / case.uy_mm, -0.75)
        # Independently replay the two drained +N*y head shears under
        # force control using the standard multi-step axial load path.
        drained = next(c for c in cases if c.condition == "drained" and c.direction == 1)
        general, materials, water, profiles = axial._alp_profiles(
            axial.SoilProfile.from_dict(SOIL), axial.GroundwaterData(), "C30/37", 0.8, {})
        _, profile, design = next(item for item in profiles if item[0] == "drained")
        for i, p in enumerate(piles):
            m = gl.models
            force = math.hypot(drained.fx_kn[i], drained.fy_kn[i])
            case = m.AnalysisInput(
                general=general, materials=materials, soil=profile, groundwater=water,
                pile=m.PileData(head_level_m=0., toe_level_m=-6., diameter_m=p.diameter_m),
                loads=(m.LoadData(level_m=0., lateral_force_kn=force),), restraints=(),
                vertical_loads=m.VerticalLoadData(axial_force_kn=10),
                axial_design=design, rc_design=m.RCDesignData(enabled=False))
            report = gl.analysis._analyze_core(case, direction=1).result
            self.assertAlmostEqual(report.nodes.displacement_m[0]*1000, drained.movement_mm, places=5)

    def test_lateral_limit(self):
        result = group_optimisation.optimise_group(
            [(0, 0)], 10, 1, {0.45: 5}, SOIL, RATES, min_depth_m=5,
            hx_kn=2, hy_kn=1, lateral_limit_mm=0.0001, **ELASTIC)
        self.assertEqual(result.status, "infeasible")

    def test_biaxial_equilibrium(self):
        # Three supports make the reactions statically determinate.
        piles = [group_settlement.GroupPile(x, y, 6, 0.45, 32000)
                 for x, y in [(0, 0), (2, 0), (0, 3)]]
        options = dict(ELASTIC, allow_rotation=True)
        response = group_settlement.rigid_cap_settlement(
            piles, 60, moment_x_knm=90, moment_y_knm=-40, **options)
        for p, q, expected, w in zip(piles, response.reactions_kn, (10, 20, 30),
                                      response.head_settlements_mm):
            self.assertAlmostEqual(q, expected)
            self.assertAlmostEqual(w, response.settlement_mm + 1000 * (
                p.y_m * response.rotation_x_rad - p.x_m * response.rotation_y_rad))
        with self.assertRaises(group_settlement.InvalidLayoutError):
            group_settlement.rigid_cap_settlement(
                piles[:2] + [group_settlement.GroupPile(4, 0, 6, 0.45, 32000)], 60, **options)

    def test_distinct_design_moments(self):
        result = group_optimisation.optimise_group(
            [(0, 0), (2, 0), (0, 3)], 21, 1, {0.45: 6}, SOIL, RATES,
            design_load_kn=30, moment_x_knm=21, moment_y_knm=-14,
            design_moment_x_knm=36, design_moment_y_knm=-20, min_depth_m=6,
            **dict(ELASTIC, allow_rotation=True))
        self.assertEqual(result.status, "optimal")
        for q in result.best.settlement.reactions_kn:
            self.assertAlmostEqual(q, 7)
        for q, expected in zip(result.best.design_reactions_kn, (8, 10, 12)):
            self.assertAlmostEqual(q, expected)

    def test_against_enumeration(self):
        # Bare cost is a lower bound. A verified plain pile solution attaining
        # it proves optimality even without pricing every reinforced alternative.
        ep = cages.models.MaterialSelection(concrete_grade="C30/37").concrete.elastic_modulus_mpa
        rows = axial.capacity_schedule(DEPTHS, [0], SOIL).rows
        choices = [None] + [r for r in rows if r.depth_m >= 4.5]
        feasible = []
        for combination in itertools.product(choices, repeat=len(LAYOUT)):
            active = [(xy, row) for xy, row in zip(LAYOUT, combination) if row is not None]
            if not active:
                continue
            piles = [group_settlement.GroupPile(*xy, r.depth_m, r.diameter_m, ep) for xy, r in active]
            result = group_settlement.rigid_cap_settlement(piles, 30, **ELASTIC)
            if all(0 <= q <= r.result.capacity for (_, r), q in zip(active, result.reactions_kn)):
                feasible.append((result.settlement_mm * 22 / 30, sum(RATES.base_cost(r) for _, r in active)))

        for limit, count in [(1, 1), (0.08, 2), (0.04, 0)]:
            with self.subTest(limit=limit):
                expected = min((c for w, c in feasible if w <= limit), default=None)
                result = search(limit, max_layouts=None)
                if count == 0:
                    self.assertIsNone(expected)
                    self.assertEqual(result.status, "infeasible")
                    continue
                self.assertEqual(result.status, "optimal")
                best = result.best
                self.assertAlmostEqual(best.total_cost, expected)
                self.assertEqual(len(best.piles), count)
                self.assertEqual(sorted(best.position_numbers + best.omitted_positions), [1, 2, 3])
                self.assertLessEqual(best.settlement.settlement_mm, limit)
                self.assertAlmostEqual(math.fsum(best.design_reactions_kn), 30)
                self.assertAlmostEqual(math.fsum(best.settlement.reactions_kn), 22)
                self.assertEqual(best.settlement.flexibility_mm_per_kn.shape, (count, count))
                for i, p, price in zip(best.position_numbers, best.piles, best.prices):
                    self.assertEqual((p.x_m, p.y_m), LAYOUT[i - 1])
                    self.assertEqual((p.length_m, p.diameter_m), (price.depth_m, price.diameter_m))

    def test_fixed_and_limited_search(self):
        fixed = search(1, allow_omissions=False)
        self.assertEqual(fixed.best.omitted_positions, ())
        self.assertEqual(fixed.best.position_numbers, (1, 2, 3))
        self.assertEqual(search(1, max_layouts=1).status, "best_found")


if __name__ == "__main__":
    unittest.main()
