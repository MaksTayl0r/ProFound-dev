"""Calculation extracts from ALP Chris v1.6.6 rc_section and rc_design.

Funnel uses the EC2 fibre solver, circular truss geometry, detailing and anchorage.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import combinations
from functools import lru_cache

import numpy as np
from scipy.optimize import minimize

from .materials import get_steel
from .models import AnalysisInput

# ============================== INPUTS =================================
SHAPE = "circle"                 # automatic weak-axis cage search requires "circle"
DIAMETER_MM = 450.0
WIDTH_MM, HEIGHT_MM = 400.0, 600.0

# Circular longitudinal cage. COVER_MM is CLEAR cover from the concrete
# perimeter to the OUTSIDE of the longitudinal bar. Bars are evenly spaced.
BAR_COUNT = 5
BAR_DIAMETER_MM = 10.0
COVER_MM = 70.0
BAR_START_ANGLE_DEG = 0.0         # polar angle of first bar from global +x

# For rectangles/manual layouts, retain the old fixed-axis option.
BENDING_AXIS = "x"                # "x": strain varies with y; "y": with x
AUTO_WEAKEST_DIRECTION = True     # circular regular cage: choose weakest ULS direction

FCK_MPA = 25.0                    # cylinder strength, normal-weight concrete
ECM_MPA = None                    # None: Table 3.1 quartzite-aggregate estimate
PILE_CONSTRUCTION_FACTOR = 1.1   # use 1.1 where EC2 2.4.2.5 requires it
FYK_MPA = 500.0
STEEL_CLASS = "B"                 # A/B/C sets minimum k and epsilon_uk
ES_MPA = 200_000.0

LEVELS = 81                      # axial-force levels per model
RESOLUTION = 72                  # quadrature subdivisions; 8 points each
PROBE_AXIAL_KN = [0.0, 500.0, 1000.0, 2000.0]
# =======================================================================

LABELS = {
    "parabola": "Parabola-rectangle (3.1.7)",
    "nonlinear": "Nonlinear design law (5.8.6): section envelope",
}


@dataclass(frozen=True)
class Materials:
    fck: float = FCK_MPA
    ecm_input: float | None = ECM_MPA
    fyk: float = FYK_MPA
    es: float = ES_MPA
    steel_class: str = STEEL_CLASS
    pile_factor: float = PILE_CONSTRUCTION_FACTOR
    gamma_c: float = 1.5
    gamma_s: float = 1.15
    gamma_ce: float = 1.2
    alpha_cc: float = .85
    central_fyk: float | None = None
    central_es: float = 200_000.0
    central_gamma_s: float = 1.15
    central_eud: float = .01

    def __post_init__(self):
        if not 12 <= self.fck <= 90 or not 400 <= self.fyk <= 600:
            raise ValueError("Scope: 12 <= fck <= 90 MPa; 400 <= fyk <= 600 MPa.")
        if self.steel_class not in ("A", "B", "C"):
            raise ValueError("steel_class must be A, B or C")
        values = (self.es, self.pile_factor, self.gamma_c, self.gamma_s,
                  self.gamma_ce, self.alpha_cc, self.ecm)
        if not all(np.isfinite(x) and x > 0 for x in values):
            raise ValueError("Material properties and factors must be finite and positive")
        if self.pile_factor < 1:
            raise ValueError("pile_factor cannot reduce the concrete safety factor")
        if self.eud <= self.fyd/self.es:
            raise ValueError("Steel ultimate design strain must exceed yield strain")
        if self.central_fyk is not None and (not 0 < self.central_fyk/self.central_gamma_s
                                              < self.central_es*self.central_eud):
            raise ValueError("central threadbar design strain must exceed its yield strain")

    @property
    def fcd(self):
        return self.alpha_cc*self.fck/(self.gamma_c*self.pile_factor)

    @property
    def fyd(self):
        return self.fyk/self.gamma_s

    @property
    def ecm(self):
        return self.ecm_input if self.ecm_input is not None else 22000*((self.fck+8)/10)**.3

    @property
    def ecd(self):
        return self.ecm/self.gamma_ce

    @property
    def hardening_k(self):
        return {"A": 1.05, "B": 1.08, "C": 1.15}[self.steel_class]

    @property
    def euk(self):
        return {"A": .025, "B": .05, "C": .075}[self.steel_class]

    @property
    def eud(self):
        return .9*self.euk

    def concrete_parameters(self, model):
        if model not in LABELS:
            raise ValueError(
                f"Unsupported ULS concrete model {model!r}; use 'parabola' or 'nonlinear'."
            )
        f = self.fck
        if model == "nonlinear":
            peak = min(.7*(f+8)**.31, 2.8)/1000
            ultimate = (3.5 if f <= 50 else 2.8+27*((90-f)/100)**4)/1000
            return peak, ultimate, None
        peak = (2.0 if f <= 50 else 2.0+.085*(f-50)**.53)/1000
        ultimate = (3.5 if f <= 50 else 2.6+35*((90-f)/100)**4)/1000
        exponent = 2.0 if f <= 50 else 1.4+23.4*((90-f)/100)**4
        return peak, ultimate, exponent

    def steel_stress(self, strain):
        a = np.abs(strain)
        ey = self.fyd/self.es
        slope = (self.hardening_k-1)*self.fyd/(self.euk-ey)
        stress = np.where(a <= ey, self.es*a, self.fyd+slope*(a-ey))
        if self.central_fyk is not None and np.ndim(strain) and np.size(strain):
            stress = np.asarray(stress)
            stress[-1] = min(
                self.central_es * float(np.abs(np.asarray(strain)[-1])),
                self.central_fyk / self.central_gamma_s)
        return np.sign(strain)*stress  # admissible strains enforced by solver

    def bar_eud(self, count):
        values = np.full(count, self.eud)
        if count and self.central_fyk is not None:
            values[-1] = self.central_eud
        return values

    def bar_es(self, count):
        values = np.full(count, self.es)
        if count and self.central_fyk is not None:
            values[-1] = self.central_es
        return values

    def bar_fyd(self, count):
        values = np.full(count, self.fyd)
        if count and self.central_fyk is not None:
            values[-1] = self.central_fyk / self.central_gamma_s
        return values

    def concrete_stress(self, strain, model):
        e = np.maximum(strain, 0.)
        peak, _, exponent = self.concrete_parameters(model)
        if model == "parabola":
            return self.fcd*(1-np.maximum(1-e/peak, 0.)**exponent)
        if model == "nonlinear":
            eta = e/peak
            k = 1.05*self.ecd*peak/self.fcd
            if k <= 1:
                raise ValueError("Supplied Ecm gives an inadmissible nonlinear curve (k <= 1).")
            return self.fcd*(k*eta-eta**2)/(1+(k-2)*eta)
        raise ValueError(f"Unsupported concrete model: {model!r}")


def circular_cage_bars(diameter, count, bar_diameter, cover, start_angle_deg=0.0):
    """Evenly spaced circular cage; cover is clear cover to the bar surface."""
    if not isinstance(count, (int, np.integer)) or count < 2:
        raise ValueError("BAR_COUNT must be an integer >= 2")
    if not all(np.isfinite(v) and v > 0 for v in (diameter, bar_diameter, cover)):
        raise ValueError("Diameter, bar diameter and cover must be finite and positive")
    centre_radius = diameter/2 - cover - bar_diameter/2
    if centre_radius <= 0:
        raise ValueError("Cover/bar diameter leave no positive bar-centre radius")
    angles = np.deg2rad(start_angle_deg) + np.arange(count)*2*np.pi/count
    bars = [(float(centre_radius*np.cos(t)), float(centre_radius*np.sin(t)), float(bar_diameter))
            for t in angles]
    # Adjacent chord distance is the minimum centre-to-centre distance.
    if 2*centre_radius*np.sin(np.pi/count) < bar_diameter-1e-9:
        raise ValueError("Bars overlap at this count/diameter/cover")
    return bars


def default_bars(shape, diameter, width, height):
    if shape == "circle":
        return circular_cage_bars(diameter, BAR_COUNT, BAR_DIAMETER_MM, COVER_MM,
                                  BAR_START_ANGLE_DEG)
    return [(float(x), float(y), 20.) for y in (-height/2+60, height/2-60)
            for x in np.linspace(-width/2+60, width/2-60, 3)]


def disk_above(cut, radius, centre=0.):
    """Area and first moment above cut for a disk, about section centre."""
    t = np.clip((cut-centre)/radius, -1., 1.)
    root = np.sqrt(max(0., 1-t*t))
    area = radius**2*(np.arccos(t)-t*root)
    first = centre*area + 2/3*radius**3*root**3
    return area, first


class Section:
    def __init__(self, shape=SHAPE, diameter=DIAMETER_MM, width=WIDTH_MM,
                 height=HEIGHT_MM, bars=None, axis=BENDING_AXIS, resolution=RESOLUTION,
                 neutral_axis_deg=None):
        if shape not in ("circle", "rectangle") or axis not in ("x", "y"):
            raise ValueError("Use circle/rectangle and bending axis x/y")
        if not all(np.isfinite(x) and x > 0 for x in (diameter, width, height)):
            raise ValueError("Section dimensions must be finite and positive")
        if not isinstance(resolution, int) or resolution < 16:
            raise ValueError("resolution must be an integer >= 16")
        self.shape, self.axis = shape, axis
        self.diameter, self.width, self.height = diameter, width, height
        self.resolution = resolution
        self.neutral_axis_deg = neutral_axis_deg
        bars = default_bars(shape, diameter, width, height) if bars is None else bars
        self.bars = np.asarray(bars, dtype=float)
        if self.bars.size == 0:
            self.bars = np.empty((0, 3), dtype=float)
        if self.bars.ndim != 2 or self.bars.shape[1] != 3:
            raise ValueError("Bars must be supplied as (x, y, diameter) rows")
        if not np.all(np.isfinite(self.bars)) or np.any(self.bars[:, 2] <= 0):
            raise ValueError("Invalid bar coordinates/diameters")
        self.radii = self.bars[:, 2]/2
        for (x,y,_), r in zip(self.bars, self.radii):
            inside = (np.hypot(x,y)+r <= diameter/2 if shape == "circle" else
                      abs(x)+r <= width/2 and abs(y)+r <= height/2)
            if not inside:
                raise ValueError("A reinforcement bar lies outside the concrete section")
        for i,j in combinations(range(len(self.bars)), 2):
            if np.linalg.norm(self.bars[i,:2]-self.bars[j,:2]) < self.radii[i]+self.radii[j]-1e-9:
                raise ValueError("Reinforcement bars overlap")
        self.h = diameter if shape == "circle" else (height if axis == "x" else width)
        self.b = diameter if shape == "circle" else (width if axis == "x" else height)
        if shape == "circle" and neutral_axis_deg is not None:
            # Local y' is perpendicular to the neutral axis. A positive y' fibre
            # is compressed by positive curvature. The neutral-axis angle is
            # measured counter-clockwise from global +x.
            t = np.deg2rad(float(neutral_axis_deg))
            self.bar_y = -self.bars[:,0]*np.sin(t) + self.bars[:,1]*np.cos(t)
        else:
            self.bar_y = self.bars[:, 1 if axis == "x" else 0]
        self.as_bar = np.pi*self.radii**2
        self.gross_area = np.pi*diameter**2/4 if shape == "circle" else width*height
        self.net_area = self.gross_area-self.as_bar.sum()
        # Split at all bar tips so actual concrete holes are integrated accurately.
        cuts = np.unique(np.r_[np.linspace(-self.h/2, self.h/2, resolution+1),
                                self.bar_y-self.radii, self.bar_y+self.radii])
        q,w = np.polynomial.legendre.leggauss(8)
        mid, half = (cuts[1:]+cuts[:-1])/2, np.diff(cuts)/2
        self.y = (mid[:,None]+half[:,None]*q).ravel()
        weight = (half[:,None]*np.broadcast_to(w, (len(half),8))).ravel()
        breadth = (2*np.sqrt(np.maximum((self.h/2)**2-self.y**2, 0.))
                   if shape == "circle" else np.full_like(self.y, self.b))
        for cy,r in zip(self.bar_y, self.radii):
            breadth -= 2*np.sqrt(np.maximum(r*r-(self.y-cy)**2, 0.))
        self.area_weights = weight*np.maximum(breadth, 0.)

    def concrete_above(self, cut):
        if self.shape == "circle":
            area, first = disk_above(cut, self.h/2)
        else:
            c = np.clip(cut, -self.h/2, self.h/2)
            area = self.b*(self.h/2-c)
            first = self.b*((self.h/2)**2-c*c)/2
        for cy,r in zip(self.bar_y, self.radii):
            a,s = disk_above(cut,r,cy)
            area,first = area-a, first-s
        return area,first


class Calculator:
    SCALE = .0035

    def __init__(self, section, material, model):
        if model not in LABELS:
            raise ValueError(
                f"Unsupported ULS concrete model {model!r}; use 'parabola' or 'nonlinear'."
            )
        self.s, self.m, self.model = section, material, model
        peak, ultimate, _ = material.concrete_parameters(model)
        # u=(centroid strain, half-depth strain difference)/SCALE.
        a = [[1.,1.], [1.,-1.]]
        b = [ultimate/self.SCALE]*2
        if model != "nonlinear":
            # Fig.6.1 rotation about the pure-compression pivot; not epsilon_cu everywhere.
            pivot = 2*peak/ultimate-1
            a += [[1.,pivot], [1.,-pivot]]
            b += [peak/self.SCALE]*2
        for y, eud in zip(section.bar_y, material.bar_eud(len(section.bar_y))):
            r = [1.,2*y/section.h]
            a += [r, [-r[0],-r[1]]]
            b += [eud/self.SCALE]*2
        self.a,self.b = np.asarray(a),np.asarray(b)
        vertices = []
        for i,j in combinations(range(len(b)),2):
            pair = self.a[[i,j]]
            if abs(np.linalg.det(pair)) < 1e-12:
                continue
            u = np.linalg.solve(pair,self.b[[i,j]])
            if np.all(self.a@u <= self.b+1e-8):
                vertices.append(u)
        self.vertices = np.unique(np.round(vertices,12),axis=0)
        if len(self.vertices) < 3:
            raise ValueError("Reinforcement needs separation along the bending depth")
        centre = self.vertices.mean(axis=0)
        order = np.argsort(np.arctan2(*(self.vertices-centre)[:,::-1].T))
        self.vertices = self.vertices[order]
        self.n_scale = material.fcd*section.net_area + np.dot(
            material.bar_fyd(len(section.as_bar)), section.as_bar)
        self.m_scale = self.n_scale*section.h
        paths = []
        for i,v in enumerate(self.vertices):
            paths.append(np.linspace(v,self.vertices[(i+1)%len(self.vertices)],65))
        self.boundary_paths = list(paths)
        # Interior paths are important for the nonlinear descending branch.
        for v in self.vertices:
            paths.append(np.linspace(centre,v,45))
        paths.append(np.c_[np.linspace(-max(material.bar_eud(len(section.bar_y)),
                                          default=material.eud), min(peak,ultimate),80)/self.SCALE,
                           np.zeros(80)])
        self.paths = paths
        self.samples = np.vstack(paths)
        self.values = np.array([self.response(u) for u in self.samples])
        self.path_values = [np.array([self.response(u)[0] for u in path]) for path in paths]
        self.constraints = {"type":"ineq", "fun":lambda u:self.b-self.a@u,
                            "jac":lambda u:-self.a}

    def response(self,u):
        s,m = self.s,self.m
        e0,g = np.asarray(u)*self.SCALE
        eb = e0+2*g*s.bar_y/s.h
        steel = m.steel_stress(eb)*s.as_bar
        strain = e0+2*g*s.y/s.h
        forces = m.concrete_stress(strain,self.model)*s.area_weights
        nc,mc = forces.sum(),forces@s.y
        return np.array([(nc+steel.sum())/self.n_scale,
                         (mc+steel@s.bar_y)/self.m_scale])

    def axial_limits(self):
        answers = []
        for sign in (1.,-1.):
            ids = np.argsort(sign*self.values[:,0])[:6]
            candidates = [(self.values[i,0],self.samples[i]) for i in ids]
            for i in ids:
                sol = minimize(lambda u:sign*self.response(u)[0],self.samples[i],
                               method="SLSQP", constraints=self.constraints,
                               options={"ftol":1e-11,"maxiter":160})
                if sol.success and np.min(self.b-self.a@sol.x) >= -1e-7:
                    candidates.append((self.response(sol.x)[0],sol.x))
            answers.append(min(candidates,key=lambda v:sign*v[0]))
        return answers

    def at_axial(self,n,sign,previous=None,max_starts=5):
        if not isinstance(max_starts, (int, np.integer)) or max_starts < 1:
            raise ValueError("max_starts must be a positive integer")
        seeds = []
        # Cross every sampled path with the target N; keep seeds on both branches.
        for path, values in zip(self.paths, self.path_values):
            indices = np.flatnonzero((values[:-1]-n)*(values[1:]-n) <= 0)
            for i in indices:
                delta = values[i+1]-values[i]
                t = np.clip((n-values[i])/delta,0,1) if abs(delta)>1e-14 else 0.
                seeds.append(path[i]+t*(path[i+1]-path[i]))
        previous_seed = None if previous is None else np.asarray(previous, dtype=float)
        if not seeds:
            seeds = [self.samples[i] for i in np.argsort(abs(self.values[:,0]-n))[:6]]
        seeds.sort(key=lambda u:-sign*self.response(u)[1])
        if previous_seed is not None:
            # Continuation along an interaction-envelope branch is normally the
            # best seed by a large margin. Keep it first, then retain a small
            # number of independent path-crossing seeds as local-optimum guards.
            seeds = [previous_seed] + [
                seed for seed in seeds
                if np.linalg.norm(np.asarray(seed) - previous_seed) > 1.0e-10
            ]
        constraints = (self.constraints, {"type":"eq", "fun":lambda u:self.response(u)[0]-n})
        valid = []
        for seed in seeds[:max_starts]:
            sol = minimize(lambda u:-sign*self.response(u)[1],seed,
                           method="SLSQP",constraints=constraints,
                           options={"ftol":2e-11,"maxiter":160})
            v = self.response(sol.x)
            # SLSQP can return a failure status close to the compressive apex
            # despite having reached an excellent feasible equilibrium point.
            # Audit the actual equilibrium/strain constraints rather than trusting
            # the status flag alone.
            if (abs(v[0]-n)<1e-7 and np.min(self.b-self.a@sol.x)>-1e-7):
                valid.append((v,sol.x))
        if not valid:
            raise RuntimeError(f"{self.model}: equilibrium optimisation failed at "
                               f"N={n*self.n_scale/1000:.6g} kN, direction {sign:+g}")
        return max(valid,key=lambda item:sign*item[0][1])

def _steel_class(case: AnalysisInput) -> str:
    name = case.materials.steel_grade.strip().upper()
    suffix = name[-1:] if name else ""
    if suffix not in {"A", "B", "C"}:
        raise ValueError(
            f"Cannot infer EC2 ductility class A/B/C from steel grade {case.materials.steel_grade!r}"
        )
    return suffix


def _section_and_material(case: AnalysisInput) -> tuple[Section, Materials]:
    design = case.rc_design
    diameter_mm = 1000.0 * case.pile.diameter_m
    # ``clear_cover_mm`` is cover to the outermost transverse reinforcement.
    # The longitudinal cage therefore sits one full shear-bar diameter further in.
    longitudinal_clear_cover_mm = design.clear_cover_mm + 2.0 * design.shear_bar_radius_mm
    bars = circular_cage_bars(
        diameter_mm, design.bar_count, design.bar_diameter_mm,
        longitudinal_clear_cover_mm, design.bar_start_angle_deg,
    ) if design.bar_count else []
    if design.central_bar.enabled and design.central_bar.diameter_mm > 0:
        bars = [*bars, (0.0, 0.0, design.central_bar.diameter_mm)]
    concrete = case.materials.concrete
    steel = case.materials.steel
    from .central_bars import central_type
    special = (central_type(design.central_bar.bar_type)
               if design.central_bar.enabled and design.central_bar.diameter_mm > 0 else None)
    section = Section(
        shape="circle",
        diameter=diameter_mm,
        width=diameter_mm,
        height=diameter_mm,
        bars=bars,
        axis="x",
        resolution=design.resolution,
    )
    material = Materials(
        fck=concrete.compressive_strength_mpa,
        ecm_input=design.ecm_mpa,
        fyk=steel.yield_strength_mpa,
        es=steel.elastic_modulus_mpa,
        steel_class=_steel_class(case),
        pile_factor=design.pile_construction_factor,
        gamma_c=concrete.material_factor,
        gamma_s=steel.material_factor,
        alpha_cc=concrete.compression_coefficient,
        **({"central_fyk": special.yield_strength_mpa,
            "central_es": special.elastic_modulus_mpa,
            "central_gamma_s": special.material_factor,
            "central_eud": special.design_strain_limit} if special else {}),
    )
    return section, material


def _effective_transverse_diameter_mm(design) -> float:
    """Area-equivalent outside diameter for a welded helix assembly.

    A welded two-strand helix contributes twice the transverse steel area.
    For cage geometry and clear-spacing checks it is conservatively idealised
    as one round bar with the same total area, so d_eq = sqrt(n) * d_strand.
    Links always use one physical bar.
    """

    strand_diameter = 2.0 * design.shear_bar_radius_mm
    multiplicity = (
        design.shear_helix_count
        if design.shear_reinforcement_type == "helix"
        else 1
    )
    return float(strand_diameter * np.sqrt(float(multiplicity)))


@lru_cache(maxsize=1)
def _link_quadrature():
    return np.polynomial.legendre.leggauss(64)


def _orr_shear_geometry(case: AnalysisInput) -> dict[str, float]:
    """Return Orr/Turmo circular-section geometry in mm.

    The regular longitudinal cage is idealised as a continuous half-ring in
    tension, giving its tension-chord centroid at 2*r_s/pi from the section
    centre.  The user-requested Orr simplification z = 0.77d is then applied.
    """

    design = case.rc_design
    diameter = 1000.0 * case.pile.diameter_m
    radius = diameter / 2.0
    effective_shear_diameter = _effective_transverse_diameter_mm(design)
    shear_bar_radius = effective_shear_diameter / 2.0
    long_bar_radius = design.bar_diameter_mm / 2.0

    r_sv = radius - design.clear_cover_mm - shear_bar_radius
    r_s = radius - design.clear_cover_mm - effective_shear_diameter - long_bar_radius
    if r_sv <= 0.0 or r_s <= 0.0:
        raise ValueError("reinforcement and cover do not fit inside the circular pile section")

    d = radius + 2.0 * r_s / np.pi
    z = 0.77 * d
    z0 = d - radius

    # Orr Eq. (6): circular link effectiveness.  Fixed Gauss integration is
    # deterministic and avoids adding another iterative solver to the ULS check.
    q, w = _link_quadrature()
    x = 0.5 * (q + 1.0)
    radicand = 1.0 - ((z0 - z * x) / r_sv) ** 2
    lambda1 = 0.5 * float(np.sum(w * np.sqrt(np.clip(radicand, 0.0, None))))
    lambda1 = float(np.clip(lambda1, 0.0, 1.0))

    if design.shear_reinforcement_type == "helix":
        lambda2 = float(
            (1.0 + (design.shear_spacing_mm / (2.0 * np.pi * r_sv)) ** 2) ** -0.5
        )
    else:
        lambda2 = 1.0

    c = d - z
    e = (diameter + 2.0 * r_sv) / 2.0 - d
    bw_c = 2.0 * np.sqrt(max(0.0, c * (2.0 * radius - c)))
    bw_t = 2.0 * np.sqrt(max(0.0, e * (2.0 * r_sv - e)))
    if bw_c <= 0.0 or bw_t <= 0.0:
        raise ValueError("Orr equivalent web width is non-positive for the selected cage geometry")

    return {
        "diameter": diameter,
        "radius": radius,
        "r_sv": r_sv,
        "r_s": r_s,
        "d": d,
        "z": z,
        "z0": z0,
        "lambda1": lambda1,
        "lambda2": lambda2,
        "effective_transverse_diameter": effective_shear_diameter,
        "bw": min(float(bw_c), float(bw_t)),
    }


def _alpha_cw(n_kn: float, fcd_mpa: float, concrete_area_mm2: float) -> float:
    sigma_cp = max(0.0, n_kn * 1000.0 / concrete_area_mm2)
    if sigma_cp <= 0.0:
        return 1.0
    ratio = sigma_cp / fcd_mpa
    if ratio <= 0.25:
        return 1.0 + ratio
    if ratio <= 0.50:
        return 1.25
    if ratio < 1.0:
        return 2.5 * (1.0 - ratio)
    return 0.0


def _shear_coefficients(case, material, geometry):
    """Action-independent link, crushing and axial coefficients."""
    design = case.rc_design
    shear_steel = get_steel(design.shear_steel_grade)
    fywd = shear_steel.yield_strength_mpa / shear_steel.material_factor
    # One circular link / one helix crosses the shear plane twice.  A double
    # helix is idealised as two coincident helical bars with the same pitch,
    # i.e. twice the effective transverse steel area at the same r_sv.
    multiplicity = design.shear_helix_count if design.shear_reinforcement_type == "helix" else 1
    asw = multiplicity * 2.0 * np.pi * design.shear_bar_radius_mm**2
    a = (
        geometry["lambda1"]
        * geometry["lambda2"]
        * (asw / design.shear_spacing_mm)
        * geometry["z"]
        * fywd
    )

    long_area = design.bar_count * np.pi * (design.bar_diameter_mm / 2.0) ** 2
    gross_area = np.pi * geometry["radius"] ** 2
    concrete_area = max(gross_area - long_area, 1.0)
    nu1 = max(0.0, 0.6*(1.0-material.fck/250.0))
    return (float(a), float(geometry["bw"]*geometry["z"]*nu1*material.fcd),
            float(material.fcd*concrete_area/1000))


def _shear_capacity_at(
    case: AnalysisInput,
    material: Materials,
    geometry: dict[str, float],
    n_kn: float,
) -> tuple[float, float, float, float, float]:
    """Return VRd, VRd,s, VRd,max, cot(theta), alpha_cw in kN/dimensionless."""

    a, crush, fc = _shear_coefficients(case,material,geometry)
    alpha_cw = _alpha_cw(n_kn, material.fcd, fc*1000/material.fcd)
    b = alpha_cw*crush

    # UK NA 6.2.3(2): where shear coexists with externally applied tension,
    # cot(theta) is taken as 1.0.  Otherwise choose the variable strut angle
    # that maximises the smaller of link yielding and concrete-strut crushing.
    if n_kn < -1.0e-9:
        candidates = [1.0]
    else:
        candidates = [1.0, 2.5]
        if a > 0.0 and b / a > 1.0:
            intersection = np.sqrt(max(0.0, b / a - 1.0))
            if 1.0 <= intersection <= 2.5:
                candidates.append(float(intersection))

    best = None
    for cot_theta in candidates:
        v_s = a * cot_theta / 1000.0
        v_max = (
            b / (cot_theta + 1.0 / cot_theta) / 1000.0
            if b > 0.0 else 0.0
        )
        v_rd = min(v_s, v_max)
        item = (v_rd, v_s, v_max, cot_theta, alpha_cw)
        if best is None or item[0] > best[0]:
            best = item
    assert best is not None
    return tuple(float(x) for x in best)


def _gross_area_mm2(case: AnalysisInput) -> float:
    diameter_mm = 1000.0 * case.pile.diameter_m
    return float(np.pi * diameter_mm**2 / 4.0)


def _minimum_longitudinal_area_mm2(
    case: AnalysisInput,
    axial_forces_kn: tuple[float, ...],
    steel_grade: str,
) -> float:
    """Minimum reinforced-pile longitudinal steel area.

    Uses the EC2 bored-pile Table 9.6N / EN 1536 Table 5 area and also
    retains the EC2 column minimum based on the maximum compressive NEd.
    The larger requirement governs.
    """

    area_mm2 = _gross_area_mm2(case)
    area_m2 = area_mm2 / 1.0e6
    if area_m2 <= 0.5 + 1.0e-12:
        pile_min = 0.005 * area_mm2
    elif area_m2 <= 1.0 + 1.0e-12:
        pile_min = 2500.0
    else:
        pile_min = 0.0025 * area_mm2

    steel = get_steel(steel_grade)
    fyd = steel.yield_strength_mpa / steel.material_factor
    n_comp = max(0.0, max(axial_forces_kn))
    column_min = max(0.10 * n_comp * 1000.0 / fyd, 0.002 * area_mm2)
    return float(max(pile_min, column_min))


def _longitudinal_detailing_ok(
    case: AnalysisInput,
    bar_count: int,
    bar_diameter_mm: float,
    shear_bar_diameter_mm: float,
    minimum_area_mm2: float,
) -> tuple[bool, str]:
    """Check discrete bored-pile cage geometry before expensive ULS analysis."""

    # BS EN 1992-1-1:2004+A1:2014 9.8.5: >= H16 and >= 6 bars.
    if bar_diameter_mm < 16.0 - 1.0e-9:
        return False, "EC2 bored-pile minimum longitudinal diameter is 16 mm"
    if bar_count < 6:
        return False, "EC2 bored-pile minimum is six longitudinal bars"

    gross = _gross_area_mm2(case)
    as_long = bar_count * np.pi * bar_diameter_mm**2 / 4.0
    if as_long < minimum_area_mm2 - 1.0e-7:
        return False, "longitudinal steel area is below the governing minimum"
    if as_long > 0.04 * gross + 1.0e-7:
        return False, "longitudinal steel exceeds 4% Ac outside laps"

    radius = 500.0 * case.pile.diameter_m
    r_long = (
        radius
        - case.rc_design.clear_cover_mm
        - shear_bar_diameter_mm
        - bar_diameter_mm / 2.0
    )
    if r_long <= 0.0:
        return False, "cover and reinforcement do not fit inside the pile"

    chord_c2c = 2.0 * r_long * np.sin(np.pi / bar_count)
    chord_clear = chord_c2c - bar_diameter_mm
    if chord_clear < 100.0 - 1.0e-7:
        return False, "EN 1536 minimum clear distance between longitudinal bars is 100 mm"

    # EC2 9.8.5 uses clear distance measured around the periphery.
    arc_clear = 2.0 * np.pi * r_long / bar_count - bar_diameter_mm
    if arc_clear > 200.0 + 1.0e-7:
        return False, "EC2 bored-pile maximum clear peripheral bar spacing is 200 mm"

    # EN 1536 also limits longitudinal spacing to 400 mm; the EC2 200 mm
    # clear-periphery criterion above will normally govern, but retain it explicitly.
    if chord_c2c > 400.0 + 1.0e-7:
        return False, "EN 1536 longitudinal bar spacing exceeds 400 mm"
    return True, ""


def _transverse_detailing_ok(
    case: AnalysisInput,
    bar_diameter_mm: float,
    shear_bar_diameter_mm: float,
    shear_spacing_mm: float,
    shear_steel_grade: str,
    helix_count: int = 1,
) -> tuple[bool, str]:
    if helix_count not in {1, 2}:
        return False, "helix_count must be 1 or 2"
    if case.rc_design.shear_reinforcement_type != "helix" and helix_count != 1:
        return False, "welded paired transverse reinforcement is only implemented for helices"

    minimum_phi = max(6.0, 0.25 * bar_diameter_mm)
    if shear_bar_diameter_mm < minimum_phi - 1.0e-9:
        return False, f"transverse bar diameter must be at least {minimum_phi:g} mm"

    # EN 1536:2010 7.5.3.2 refers the clear distance between transverse bars
    # back to the main-reinforcement clear-distance rule (normally 100 mm).
    # For a welded pair use the area-equivalent assembly diameter, rather than
    # pretending the pair occupies only one strand thickness.  The short-pitch
    # route remains an explicit non-compliant override.
    multiplicity = helix_count if case.rc_design.shear_reinforcement_type == "helix" else 1
    assembly_diameter = shear_bar_diameter_mm * np.sqrt(float(multiplicity))
    if case.rc_design.optimiser_allow_short_transverse_spacing:
        if shear_spacing_mm <= assembly_diameter + 1.0e-9:
            return False, "transverse c/c spacing must exceed the effective assembly diameter"
    elif shear_spacing_mm - assembly_diameter < 100.0 - 1.0e-7:
        return False, (
            "EN 1536 transverse clear spacing is below 100 mm "
            f"(effective transverse assembly diameter {assembly_diameter:.1f} mm)"
        )

    trial_rc = replace(
        case.rc_design,
        reinforcement_mode="manual",
        shear_steel_grade=shear_steel_grade,
        shear_bar_radius_mm=shear_bar_diameter_mm / 2.0,
        shear_spacing_mm=shear_spacing_mm,
        shear_helix_count=helix_count,
    )
    trial_case = replace(case, rc_design=trial_rc)
    try:
        geometry = _orr_shear_geometry(trial_case)
    except ValueError as exc:
        return False, str(exc)

    # EC2 column transverse-spacing rule and the shear-assembly spacing rule.
    maximum_spacing = min(
        20.0 * bar_diameter_mm,
        1000.0 * case.pile.diameter_m,
        400.0,
        0.75 * geometry["d"],
    )
    if shear_spacing_mm > maximum_spacing + 1.0e-7:
        return False, f"transverse spacing exceeds EC2 maximum {maximum_spacing:.1f} mm"

    shear_steel = get_steel(shear_steel_grade)
    multiplicity = helix_count if case.rc_design.shear_reinforcement_type == "helix" else 1
    asw = multiplicity * 2.0 * np.pi * (shear_bar_diameter_mm / 2.0) ** 2
    rho_w = asw / (shear_spacing_mm * geometry["bw"])
    rho_min = 0.08 * np.sqrt(case.materials.concrete.compressive_strength_mpa) / shear_steel.yield_strength_mpa
    if rho_w < rho_min - 1.0e-12:
        return False, "transverse reinforcement is below EC2 minimum shear reinforcement ratio"

    # EC2 6.2.3 maximum effective transverse reinforcement, conservatively
    # checked with alpha_cw = 1.0.
    fywd = shear_steel.yield_strength_mpa / shear_steel.material_factor
    concrete = case.materials.concrete
    fcd = (
        concrete.compression_coefficient
        * concrete.compressive_strength_mpa
        / (concrete.material_factor * case.rc_design.pile_construction_factor)
    )
    nu1 = max(0.0, 0.6 * (1.0 - concrete.compressive_strength_mpa / 250.0))
    lhs = (asw / shear_spacing_mm) * fywd / geometry["bw"]
    rhs = 0.5 * nu1 * fcd
    if lhs > rhs + 1.0e-9:
        return False, "transverse reinforcement exceeds EC2 maximum effective shear reinforcement"
    return True, ""


def _design_anchorage_length_m(case: AnalysisInput, bar_diameter_mm: float,
                               steel_grade: str, *, center: bool = False) -> float:
    """Conservative straight-bar tension anchorage for cage curtailment."""

    concrete = case.materials.concrete
    from .central_bars import central_type
    special = (central_type(case.rc_design.central_bar.bar_type) if center else None)
    steel = special or get_steel(steel_grade)
    gamma = concrete.material_factor * case.rc_design.pile_construction_factor
    fctd = 0.7 * concrete.tensile_strength_mpa / gamma
    # Conservative non-'good' bond condition for a deep vertical cast cage.
    eta1 = 0.7
    eta2 = 1.0 if bar_diameter_mm <= 32.0 else (132.0 - bar_diameter_mm) / 100.0
    fbd = 2.25 * eta1 * eta2 * fctd
    fyd = steel.yield_strength_mpa / steel.material_factor
    lb_rqd = (bar_diameter_mm / 4.0) * fyd / fbd
    lbd = max(lb_rqd, 10.0 * bar_diameter_mm, 100.0)
    return float(lbd / 1000.0)


