"""Equal horizontal translations at pin-connected circular pile heads.

No yaw. The resultant head forces determine the required total applied torque
about the origin. Independent isotropic ALP soil springs, no lateral shadowing.
Axial reactions come from the rigid vertical settlement solution.
"""
from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import brentq

if __package__:
    from . import axial
    from ._alp import analysis, models
    from ._alp.axial import AxialCapacityError, AxialConvergenceError
else:
    import axial
    from _alp import analysis, models
    from _alp.axial import AxialCapacityError, AxialConvergenceError


class LateralError(ArithmeticError):
    """No verified common-displacement solution."""


@dataclass(frozen=True)
class LateralResponse:
    condition: str
    direction: int
    ux_mm: float
    uy_mm: float
    fx_kn: tuple[float, ...]
    fy_kn: tuple[float, ...]
    required_mz_knm: float

    @property
    def movement_mm(self):
        return math.hypot(self.ux_mm, self.uy_mm)


def lateral_cap(piles, axial_kn, soil, hx_kn, hy_kn, *, concrete_grade="C30/37",
                soil_stiffness_factor=0.8, groundwater=None, self_weight_factor=1.35,
                concrete_unit_weight_kn_m3=25., **options):
    """Solve each drainage and signed N*y case at the supplied load level.

    Use self_weight_factor=1 for service. Forces are applied to the piles.
    Positive torque is sum(x Fy - y Fx). Free head bending, no applied couples.
    """
    piles, axial_kn = tuple(piles), tuple(axial_kn)
    if not piles or len(piles) != len(axial_kn):
        raise ValueError("Supply one axial reaction per installed pile")
    if isinstance(soil, axial.Mapping):
        soil = axial.SoilProfile.from_dict(soil)
    if groundwater is None:
        groundwater = axial.GroundwaterData()
    elif isinstance(groundwater, axial.Mapping):
        groundwater = axial.GroundwaterData(**groundwater)
    general, materials, water, profiles = axial._alp_profiles(
        soil, groundwater, concrete_grade, soil_stiffness_factor, options)
    hx = axial._finite_real(hx_kn, "hx_kn")
    hy = axial._finite_real(hy_kn, "hy_kn")
    total = math.hypot(hx, hy)
    head = soil.top_level_m
    results = []
    for condition, profile, design in profiles:
        cases = []
        for p, q in zip(piles, axial_kn):
            vertical = models.VerticalLoadData(
                axial_force_kn=q, input_basis="design", include_pile_self_weight=True,
                concrete_unit_weight_kn_m3=concrete_unit_weight_kn_m3,
                gamma_g_unfavourable=self_weight_factor, gamma_g_favourable=self_weight_factor,
                self_weight_factor=self_weight_factor, load_increments=1)
            cases.append(models.AnalysisInput(
                general=general, materials=materials, groundwater=water, soil=profile,
                pile=models.PileData(head_level_m=head, toe_level_m=head-p.length_m,
                                     diameter_m=p.diameter_m),
                loads=(models.LoadData(level_m=head, lateral_force_kn=None,
                                       lateral_displacement_m=0., moment_kn_m=0.),),
                restraints=(), vertical_loads=vertical, axial_design=design,
                rc_design=models.RCDesignData(enabled=False)))
        for direction in (1, -1):
            try:
                u, forces = _balance(cases, direction, total)
            except (analysis.AnalysisError, AxialCapacityError, AxialConvergenceError,
                    np.linalg.LinAlgError) as exc:
                raise LateralError(f"{condition}, direction {direction}: {exc}") from exc
            cx, cy = (hx / total, hy / total) if total else (0., 0.)
            fx = tuple(f*cx for f in forces)
            fy = tuple(f*cy for f in forces)
            torque = math.fsum(p.x_m*y - p.y_m*x for p, x, y in zip(piles, fx, fy))
            results.append(LateralResponse(condition, direction, u*cx, u*cy, fx, fy, torque))
    return tuple(results)


def _balance(cases, direction, total):
    """Find common head displacement in mm. Each ALP solve includes N*y."""
    from dataclasses import replace
    cache = {0.: (0.,)*len(cases)}
    if not total:
        return 0., cache[0.]
    systems = []
    for case in cases:
        mesh = analysis.build_mesh(case)
        systems.append((case, mesh, analysis.build_soil_springs(case, mesh)))

    def residual(mm):
        if mm not in cache:
            forces = []
            for case, mesh, springs in systems:
                action = replace(case.loads[0], lateral_displacement_m=mm/1000)
                trial = replace(case, loads=(action,))
                sol = analysis._solve_nonlinear(trial, mesh, springs, 0., direction)
                if abs(sol.displacement[0]*1000-mm) > 1e-7:
                    raise LateralError("Head displacement mismatch")
                # No other lateral loads or restraints. N*y is a moment field
                # with zero net force. The head shear balances all springs.
                forces.append(float(np.sum(sol.component_resistance_kn)))
            cache[mm] = tuple(forces)
        return math.fsum(cache[mm]) - total

    upper = 1.
    for _ in range(18):
        if residual(upper) >= 0:
            break
        upper *= 2
    else:
        raise LateralError("Could not bracket group lateral resistance")
    u = brentq(residual, 0., upper, xtol=1e-10)
    if abs(residual(u)) > 1e-6 or min(cache[u]) < -1e-8:
        raise LateralError("Horizontal force equilibrium failed")
    return u, cache[u]
