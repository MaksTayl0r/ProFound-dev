"""Six rigid cap DOFs, vertical piles, small rotations, positive z downward.

ALP bending in two planes with one radial yield surface per soil component.
Yaw is resisted by lateral force couples, without individual shaft torsion.
Optional PIGLET lateral interaction at pile heads. Axial compatibility uses
the diffraction-corrected elastic flexibility matrix. ALP provides N(z).
"""
from dataclasses import dataclass, replace
from types import SimpleNamespace
import math
import numpy as np
from scipy.linalg import solve_banded

if __package__:
    from . import axial, cages, sections, lateral_interaction as interaction
    from .group_lateral import analysis, models, LateralError, AxialCapacityError, AxialConvergenceError
    from .group_settlement import rigid_cap_settlement
else:
    import axial, cages, sections, lateral_interaction as interaction
    from group_lateral import analysis, models, LateralError, AxialCapacityError, AxialConvergenceError
    from group_settlement import rigid_cap_settlement


@dataclass(frozen=True)
class CapResponse:
    condition: str
    direction: int
    translation_mm: tuple
    rotation_rad: tuple
    head_mm: tuple
    actions: tuple  # per pile Fx, Fy, N, Mx, My in kN and kNm
    residual: tuple  # Fx, Fy, V, Mx, My, Mz
    iterations: int
    reports: tuple

    @property
    def movement_mm(self):
        return max(math.hypot(x, y) for x, y, z in self.head_mm)

    @property
    def max_settlement_mm(self):
        return max(z for x, y, z in self.head_mm)

    @property
    def reactions_kn(self):
        return tuple(a[2] for a in self.actions)

    @property
    def fx_kn(self):
        return tuple(a[0] for a in self.actions)

    @property
    def fy_kn(self):
        return tuple(a[1] for a in self.actions)


class _Pile:
    def __init__(self, case, p, fixed):
        self.case = case
        self.mesh = m = analysis.build_mesh(case)
        self.nodes, self.spring, self.limit = analysis._component_arrays(
            analysis.build_soil_springs(case, m))
        self.ei = case.pile_flexural_rigidity_kn_m2
        self.beam = analysis.assemble_global_stiffness(m.depths_m, self.ei)
        # Head slopes are du/dz = Ry and dv/dz = -Rx.
        self.h = 2 if fixed else 1
        self.maps = np.array([[[1,0,0,0,0,-p.y_m],[0,0,0,0,1,0]],
                              [[0,1,0,0,0,p.x_m],[0,0,0,-1,0,0]]])[:, :self.h]
        self.local_maps = self.maps
        self.disp = np.zeros((len(self.beam), 2))
        self.q = None

    def update(self, q, sign):
        if self.q is None or abs(q-self.q) > 1e-8:
            v = replace(self.case.vertical_loads, axial_force_kn=q,
                        min_axial_compressive_load_kn=q, max_axial_compressive_load_kn=q)
            self.n = analysis.solve_axial(replace(self.case, vertical_loads=v), self.mesh).axial_force_kn
            self.q = q
        # Move ALP moment_field_loads(sign*N*w) to the left hand side.
        k = self.beam.copy()
        f = sign*self.n
        a = 2*np.arange(len(f)-1)
        b = a+2
        dz = self.mesh.element_lengths_m
        k[a,a] += f[:-1]/dz
        k[a,b] -= f[1:]/dz
        k[b,a] -= f[:-1]/dz
        k[b,b] += f[1:]/dz
        k[1,0] += f[0]
        k[-1,-2] -= f[-1]
        amp = np.linalg.norm(self.disp[2*self.nodes], axis=1)
        self.secant = np.minimum(self.spring, self.limit / np.maximum(amp, 1e-30))
        np.add.at(k, (2*self.nodes, 2*self.nodes), self.secant)
        # Condense all free slopes and subsurface DOFs onto the rigid cap.
        h = self.h
        free = k[h:,h:]
        band = np.zeros((7, len(free)))
        radius = min(3, len(free)-1)
        for j in range(-radius, radius+1):
            band[3-j, max(0,j):len(free)+min(0,j)] = free.diagonal(j)
        self.transfer = np.vstack((np.eye(h), solve_banded((3,3), band, -k[h:,:h])))
        self.head = k[:h] @ self.transfer
        return sum(t.T @ self.head @ t for t in self.maps)

    def recover(self, motion, sign):
        top = (self.local_maps @ motion).T
        self.disp = self.transfer @ top
        shear = self.head @ top
        # Independent audit including exact radial clipping and ALP N*y loads.
        r = self.beam @ self.disp
        for axis in range(2):
            r[:,axis] -= analysis.moment_field_loads(
                self.mesh.depths_m, sign*self.n*self.disp[::2,axis])
        u = self.disp[2*self.nodes]
        scale = np.minimum(self.spring, self.limit / np.maximum(np.linalg.norm(u, axis=1), 1e-30))
        np.add.at(r, 2*self.nodes, scale[:,None]*u)
        r[:self.h] -= shear
        mx, my = (-shear[1,1], shear[1,0]) if self.h == 2 else (0., 0.)
        return (*shear[0], mx, my), np.max(np.abs(r))

    def report(self, label, action, sign):
        # Circular sections use simultaneous resultant shear and bending.
        faces = [analysis._recover_section_faces(self.mesh, d, self.ei) for d in self.disp.T]
        ma, mb, va, vb = [np.hypot(x, y) for x, y in zip(*faces)]
        m = self.mesh
        bv, bm = np.zeros(len(self.n)), np.zeros(len(self.n))
        bv[0], bm[0] = math.hypot(*action[:2]), math.hypot(*action[3:])
        for i in (0, -1):
            g = np.array([analysis.moment_field_loads(m.depths_m, sign*self.n*d[::2])
                          for d in self.disp.T])
            ext = g[:, 0 if i == 0 else -2].copy()
            couple = g[:, 1 if i == 0 else -1].copy()
            if i == 0:
                ext += action[:2]
                couple += (action[4], -action[3])
            bv[i] = max(bv[i], np.linalg.norm(ext))
            bm[i] = max(bm[i], np.linalg.norm(couple))
        nodes = SimpleNamespace(count=len(self.n), depth_below_head_m=m.depths_m,
            level_m=self.case.pile.head_level_m-m.depths_m, axial_force_kn=self.n,
            shear_above_kn=va, shear_below_kn=vb, moment_above_kn_m=ma,
            moment_below_kn_m=mb, boundary_shear_kn=bv, boundary_moment_kn_m=bm)
        return SimpleNamespace(nodes=nodes, case_label=label, directional_cases=())


def _solve(piles, cases, flex, load, fixed, condition, sign, profile):
    systems = [_Pile(case, p, fixed) for case, p in zip(cases, piles)]
    b = np.array([[0.,0.,1.,p.y_m,-p.x_m,0.] for p in piles])
    influence = np.linalg.solve(flex, 1000*b)
    vertical = b.T @ influence
    q = np.full(len(piles), load[2]/len(piles))
    # Start without geometric stiffness so a lightweight pile is not
    # rejected solely because of an arbitrary initial axial split.
    for s in systems:
        s.n = np.zeros(s.mesh.node_count)
        s.q = 0.
    q[:] = 0.
    cross = None
    for iteration in range(1, 101):
        k = vertical.copy()
        for s, n in zip(systems, q):
            k += s.update(n, sign)
        if profile is not None and len(systems) > 1:
            if cross is None:
                cross = interaction.mutual(piles, systems, profile)
            k = vertical + interaction.condense(systems, cross)
        motion = np.linalg.solve(k, load)
        fresh = influence @ motion
        actions, errors = [], []
        for s, n in zip(systems, fresh):
            (x, y, mx, my), error = s.recover(motion, sign)
            actions.append(tuple(map(float, (x, y, n, mx, my))))
            errors.append(error)
        if iteration == 1:
            for s in systems:
                s.q = None
        change = np.max(abs(fresh-q))
        q = fresh
        if iteration > 1 and change < 1e-7 and max(errors) < 1e-6:
            break
    else:
        raise LateralError("Six-DOF cap failed the nonlinear residual check")
    x, y = np.array([(p.x_m,p.y_m) for p in piles]).T
    fx, fy, n, mx, my = np.array(actions).T
    residual = np.array([fx.sum(),fy.sum(),n.sum(),mx.sum()+y@n,
                         my.sum()-x@n,x@fy-y@fx])-load
    heads = np.column_stack((motion[0]-y*motion[5], motion[1]+x*motion[5], b@motion))*1000
    if (not np.isfinite(residual).all() or max(abs(residual)) > 1e-6
            or not np.allclose(flex@n, heads[:,2], atol=1e-8, rtol=0)):
        raise LateralError("Six-DOF force, moment or compatibility check failed")
    if cross is not None:
        local = np.concatenate([s.disp[:s.h].T.ravel() for s in systems])
        forces = np.array([[a[0],a[4],a[1],-a[3]] if fixed else a[:2] for a in actions]).ravel()
        required = np.concatenate([(s.maps@motion).ravel() for s in systems])
        if not np.allclose(local+cross@forces, required, atol=1e-10, rtol=1e-9):
            raise LateralError("Pile interaction compatibility failed")
    reports = tuple(s.report(f"{condition} {sign:+d} N*y", a, sign) for s,a in zip(systems,actions))
    return CapResponse(condition, sign, tuple(map(float,motion[:3]*1000)),
        tuple(map(float,motion[3:])), tuple(tuple(map(float,h)) for h in heads),
        tuple(actions), tuple(map(float,residual)), iteration, reports)


def solve_rigid_cap(piles, soil, total_load_kn, *, g_surface_mpa, poisson,
        hx_kn=0., hy_kn=0., moment_x_knm=0., moment_y_knm=0., moment_z_knm=0.,
        head_connection="pinned", g_gradient_mpa_per_m=0., tip_to_base_ratio=1.,
        group_radius_allowance_m=0., concrete_grade="C30/37", groundwater=None,
        soil_stiffness_factor=0.8, self_weight_factor=1., concrete_unit_weight_kn_m3=25.,
        lateral_interaction=False, **options):
    """Return four compatible load cases. Moments about the cap origin at grade.
    Specify factored loads and self_weight_factor explicitly for design.
    lateral_interaction=True uses PIGLET factors with the supplied G(z) and nu.
    Fixed means bending continuity, with no pile shaft torsion spring.
    """
    if head_connection not in ("pinned", "fixed"):
        raise ValueError("head_connection must be pinned or fixed")
    piles = tuple(piles)
    if isinstance(soil, axial.Mapping):
        soil = axial.SoilProfile.from_dict(soil)
    if groundwater is None:
        groundwater = axial.GroundwaterData()
    elif isinstance(groundwater, axial.Mapping):
        groundwater = axial.GroundwaterData(**groundwater)
    general, materials, water, profiles = axial._alp_profiles(
        soil, groundwater, concrete_grade, soil_stiffness_factor, options)
    head = soil.top_level_m
    load = np.array([hx_kn,hy_kn,total_load_kn,moment_x_knm,moment_y_knm,moment_z_knm],float)
    if not np.isfinite(load).all():
        raise ValueError("Non-finite cap actions")
    flex = rigid_cap_settlement(piles, total_load_kn, allow_rotation=False,
        g_surface_mpa=g_surface_mpa, poisson=poisson, g_gradient_mpa_per_m=g_gradient_mpa_per_m,
        tip_to_base_ratio=tip_to_base_ratio, group_radius_allowance_m=group_radius_allowance_m
        ).flexibility_mm_per_kn
    lateral_profile = (g_surface_mpa,g_gradient_mpa_per_m,poisson) if lateral_interaction else None
    result = []
    for condition, profile, design in profiles:
        cases = [models.AnalysisInput(general=general, materials=materials, groundwater=water,
            soil=profile, pile=models.PileData(head_level_m=head, toe_level_m=head-p.length_m,
            diameter_m=p.diameter_m), loads=(models.LoadData(level_m=head, lateral_force_kn=0.),),
            restraints=(), vertical_loads=models.VerticalLoadData(
            self_weight_factor=self_weight_factor, concrete_unit_weight_kn_m3=concrete_unit_weight_kn_m3,
            include_pile_self_weight=True), axial_design=design, rc_design=models.RCDesignData(enabled=False))
            for p in piles]
        for sign in (1,-1):
            try:
                result.append(_solve(piles, cases, flex, load, head_connection=="fixed", condition, sign, lateral_profile))
            except (np.linalg.LinAlgError, AxialConvergenceError, AxialCapacityError) as exc:
                raise LateralError(f"{condition} {sign:+d}: {exc}") from exc
    return tuple(result)


def price_group(rows, results, schedule, rates, concrete_grade, *, steel_grade="B500B",
                clear_cover_mm=70., pile_construction_factor=1.1,
                main_bar_diameters_mm=(16,20,25,32,40), link_diameters_mm=(8,10,12,16),
                link_spacings_mm=(400,350,300,250,225,200,175,150,125),
                soil_stiffness_factor=0.8, max_workers=None):
    """Apply the existing section and cage checks to the actual biaxial faces."""
    materials = models.MaterialSelection(concrete_grade=concrete_grade, steel_grade=steel_grade,
        main_bar_diameters_mm=main_bar_diameters_mm, shear_bar_diameters_mm=link_diameters_mm)
    design = models.RCDesignData(clear_cover_mm=clear_cover_mm,
        pile_construction_factor=pile_construction_factor, shear_reinforcement_type="links",
        shear_steel_grade=steel_grade, optimiser_shear_spacings_mm=link_spacings_mm)
    prices = []
    for i, row in enumerate(rows):
        section = sections.PlainSection(row.diameter_m, concrete_grade, pile_construction_factor)
        checks = []
        for result in results:
            report = result.reports[i]
            points = tuple(sections.section_checks(section, report))
            x,y,q,mx,my = result.actions[i]
            load = axial.LoadCase(q, math.hypot(x,y), math.hypot(mx,my), name=report.case_label)
            checks.append(axial.EquilibriumCheck(load, result.condition, "pass",
                structural=max(points, key=lambda point: point.severity),
                failures=tuple(p for p in points if not p.check.passed), section_points=points))
        trial = axial.CandidateTrial(row, tuple(checks))
        search = axial.PileSearch(row, (trial,), schedule)
        item = cages.design_cage(search, materials, design, minimise_total=True)
        if item.status == "section_unresolved":
            raise LateralError("Section design unresolved")
        if item.status not in ("plain_pass", "reinforced"):
            return []
        prices.append(rates.price(item))
    return prices
