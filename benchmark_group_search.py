"""Compare the two rigid-cap searches on the illustrative 15-position trial.

Run python benchmark_group_search.py. Each timed call runs in a fresh process.
Run python benchmark_group_search.py vhm for free cap rotations with either connection.
Run python benchmark_group_search.py interaction for the lateral comparison.
Only the coordinates come from PIGLET. UK currency rates and loads are examples.
"""
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter


def run(method, *, equal_xyz=None, connection=None, interaction=False, all_piles=False):
    import numpy as np
    from benchmark_piglet import REFERENCE
    from cages import PileRates
    from group_optimisation import optimise_group

    layout = [(x, y) for x, y, *_ in REFERENCE]
    soil = dict(layers=[dict(
        name="Clay", top_level_m=0, bottom_level_m=-50,
        undrained_shear_strength_at_top_kpa=59,
        undrained_shear_strength_gradient_kpa_per_m=7.95,
        lateral_modulus_mpa=59, friction_angle_deg=0, unit_weight_kn_m3=20,
        effective_friction_angle_deg=25, earth_pressure_k=0.7,
        interface_friction_angle_deg=20, drained_lateral_modulus_mpa=40,
    )])
    rates = PileRates(150, 1200, {0.45: 60, 0.6: 75}, {0.45: 0.1, 0.6: 0.15})
    options = {} if equal_xyz is None else dict(
        hx_kn=12., hy_kn=9., design_hx_kn=16., design_hy_kn=12.,
        allow_yaw=False, allow_rotation=not equal_xyz)
    if connection:
        options = dict(hx_kn=12., hy_kn=9., moment_x_knm=35., moment_y_knm=-25.,
                       moment_z_knm=10., head_connection=connection, lateral_interaction=interaction)
    if all_piles:
        from group_settlement import GroupPile
        from rigid_cap import solve_rigid_cap
        # Same ALP concrete grade as the optimisation. Original PIGLET geometry.
        from cages import models
        ep = models.MaterialSelection(concrete_grade="C30/37").concrete.elastic_modulus_mpa
        piles = [GroupPile(x,y,l,0.6,ep) for x,y,l,_ in REFERENCE]
        cases = solve_rigid_cap(piles,soil,1200,g_surface_mpa=17.7,poisson=0.2,
            g_gradient_mpa_per_m=2.4,**options)
        assert max(max(map(abs,c.residual)) for c in cases) < 1e-6
        return dict(peak_horizontal_mm=max(c.movement_mm for c in cases),
                    peak_vertical_mm=max(c.max_settlement_mm for c in cases),
                    max_shear_kn=max(max(np.hypot(c.fx_kn,c.fy_kn)) for c in cases))
    start = perf_counter()
    result = optimise_group(
        layout, 1200, 2, {0.45: 18, 0.6: 20}, soil, rates,
        design_load_kn=1600, g_surface_mpa=17.7, poisson=0.2,
        g_gradient_mpa_per_m=2.4, max_layouts=6000, method=method, **options,
    )
    elapsed = perf_counter() - start
    b = result.best
    if b is None:
        raise RuntimeError(result.status)
    t = b.settlement
    basis = np.array([(1, p.y_m, -p.x_m) for p in b.piles])
    for q, total in [(t.reactions_kn, 1200), (b.design_reactions_kn, 1600)]:
        if connection:
            np.testing.assert_allclose(sum(q), total, atol=1e-8, rtol=0)
        elif equal_xyz:
            np.testing.assert_allclose(sum(q), total, atol=1e-8, rtol=0)
            np.testing.assert_allclose(t.head_settlements_mm, t.settlement_mm, atol=1e-9)
        else:
            np.testing.assert_allclose(basis.T @ q, [total, 0, 0], atol=1e-8, rtol=0)
    if connection:
        for cases, factor in [(b.service_lateral, 1.), (b.design_lateral, 4/3)]:
            assert len(cases) == 4
            for c in cases:
                fx,fy,n,mx,my = np.array(c.actions).T
                y,x = basis[:,1], -basis[:,2]
                actual = [sum(fx),sum(fy),sum(n),y@n+sum(mx),-x@n+sum(my),x@fy-y@fx]
                target = np.array([12.,9.,1200.,35.,-25.,10.])*factor
                np.testing.assert_allclose(actual,target,atol=1e-6,rtol=0)
                u,v,w = c.translation_mm
                a,d,e = np.array(c.rotation_rad)*1000
                np.testing.assert_allclose(c.head_mm,np.column_stack(
                    (u-y*e,v+x*e,w+y*a-x*d)),atol=1e-8,rtol=0)
                np.testing.assert_allclose(t.flexibility_mm_per_kn@n,w+y*a-x*d,atol=1e-8,rtol=0)
        print(connection, "peak service lateral mm", max(z.movement_mm for z in b.service_lateral),
              "max residual", max(max(map(abs,z.residual)) for z in b.service_lateral+b.design_lateral))
    if equal_xyz is not None:
        for cases, target in [(b.service_lateral, (12, 9)), (b.design_lateral, (16, 12))]:
            assert len(cases) == 4
            for c in cases:
                np.testing.assert_allclose([sum(c.fx_kn), sum(c.fy_kn)], target, atol=1e-6, rtol=0)
        print("Required design Mx, My (kNm)", b.required_design_moments_knm)
        print("Service", *b.service_lateral, sep="\n")
        print("Design", *b.design_lateral, sep="\n")
    motion = [t.settlement_mm, 1000*t.rotation_x_rad, 1000*t.rotation_y_rad]
    np.testing.assert_allclose(t.flexibility_mm_per_kn @ t.reactions_kn,
                               basis @ motion, atol=1e-9, rtol=0)
    assert t.max_settlement_mm <= 2
    return dict(peak_horizontal_mm=max((c.movement_mm for c in b.service_lateral), default=0.),
                max_shear_kn=max((max(np.hypot(c.fx_kn,c.fy_kn)) for c in b.service_lateral),default=0.),
                method=method, status=result.status, seconds=elapsed,
                layouts=result.layouts_checked, unresolved=result.unresolved_layouts,
                cost=b.total_cost, peak_mm=t.max_settlement_mm,
                piles=[(i, p.diameter_m, p.length_m, q) for i, p, q in
                       zip(b.position_numbers, b.piles, b.design_reactions_kn)])


def compare():
    times = {"geometry": [], "reaction": []}
    for i in range(3):
        for method in (list(times) if i % 2 == 0 else list(reversed(times))):
            raw = subprocess.check_output(
                [sys.executable, "-B", str(Path(__file__).resolve()), method], text=True)
            print(raw.strip(), flush=True)
            times[method].append(json.loads(raw)["seconds"])
    print("Median seconds", {k: median(v) for k, v in times.items()})


if __name__ == "__main__":
    if len(sys.argv) == 1:
        compare()
    elif sys.argv[1] == "interaction":
        for whole in (True, False):
            for kind in ("pinned","fixed"):
                for enabled in (False,True):
                    data = run("reaction",connection=kind,interaction=enabled,all_piles=whole)
                    print("all 15" if whole else "optimised", kind, enabled, json.dumps(data), flush=True)
    elif sys.argv[1] == "vhm":
        for kind in ("pinned", "fixed"):
            print(json.dumps(run("reaction", connection=kind)))
    elif sys.argv[1] in ("equal-xyz", "equal-xy"):
        print(json.dumps(run("reaction", equal_xyz=sys.argv[1] == "equal-xyz")))
    else:
        print(json.dumps(run(sys.argv[1])))
