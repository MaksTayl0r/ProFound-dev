"""Circular N-V-M schedules for Funnel's EC2 fibres and circular Orr links.

Units kN, kNm, m and mm. Compression positive. The existing two compression
chords govern. For each N the reinforced model gives independent signed V and
M bounds, so four corners describe its entire cross-section at that N.
"""
from __future__ import annotations
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
import csv
import math
import numpy as np

if __package__:
    from . import cages, sections
else:
    import cages, sections

rc, models = cages.rc, cages.models


def _forces(s, mat, e, g):
    """Integrate the original Gauss fibres in batches, including steel holes."""
    out = np.empty((len(e), 2))
    for start in range(0, len(e), 128):
        ix = slice(start,start+128)
        def strain(y):
            return e[ix,None] + g[ix,None]*(2*y/s.h)
        concrete = mat.concrete_stress(strain(s.y), "parabola")*s.area_weights
        steel = mat.steel_stress(strain(s.bar_y))*s.as_bar
        out[ix,0] = (concrete.sum(axis=1)+steel.sum(axis=1))/1000
        out[ix,1] = ((concrete*s.y).sum(axis=1)+(steel*s.bar_y).sum(axis=1))/1e6
    return out


def _branch(s, mat):
    """Represent the positive-curvature boundary by quadratic pieces.

    For monotone fibres, M at fixed N increases with curvature (the tangent
    is a weighted variance of fibre heights). The limiting strain is reached
    at the extreme tension bar, then concrete edge, then compression pivot.
    Between fibre stress-law transitions N and M are quadratic in path position.
    """
    peak, ultimate, exponent = mat.concrete_parameters("parabola")
    if exponent != 2 or mat.central_fyk is not None:
        raise ValueError("Schedule requires parabolic concrete <= C50/60 and a perimeter cage")
    r = -2*s.bar_y.min()/s.h
    g = (ultimate+mat.eud)/(1+r)
    vertices = np.array([[-mat.eud,0.], [ultimate-g,g],
                         [ultimate/2,ultimate/2], [peak,0.]])
    paths = []
    for left,right in zip(vertices,vertices[1:]):
        # Split at every concrete onset/plateau and steel yield crossing.
        crossings = [0.,1.]
        for y, thresholds in ((s.y,(0.,peak)), (s.bar_y,(-mat.fyd/mat.es,mat.fyd/mat.es))):
            a,b = (v[0]+v[1]*2*y/s.h for v in (left,right))
            for threshold in thresholds:
                t = np.divide(threshold-a,b-a,out=np.zeros_like(a),where=b!=a)
                crossings.extend(t[(t>0)&(t<1)])
        knots = np.unique(crossings)
        knots = knots[np.r_[np.diff(knots)>1e-13,True]]
        paths.append(left+knots[:-1,None]*(right-left))
    knots = np.vstack([*paths,vertices[-1]])
    ends = _forces(s,mat,*knots.T)
    middle = _forces(s,mat,*((knots[:-1]+knots[1:])/2).T)
    # Remove machine-precision duplicate events at adjacent bar tips.
    keep = np.diff(ends[:,0])>1e-10
    if np.min(np.diff(ends[:,0])) < -1e-8:
        raise ArithmeticError("Non-monotone axial strain path")
    a = 2*(ends[1:]+ends[:-1]-2*middle)
    b = np.diff(ends,axis=0)-a
    data = np.column_stack((ends[:-1],b,a,ends[1:,0]))[keep]
    data.setflags(write=False)
    return data


def _moment(curve, n):
    # Invert N(t)=N0+b*t+a*t² on its actual fibre segment. No interpolation
    # between sampled axial levels or extrapolation at the axial limits.
    k = np.searchsorted(curve[:,6], n).clip(0,len(curve)-1)
    n0,m0,b,c,a,d,_ = curve[k].T
    delta = np.maximum(n-n0,0.)
    denom = b+np.sqrt(np.maximum(b*b+4*a*delta,0.))
    t = np.divide(2*delta,denom,out=np.zeros_like(delta),where=denom>0).clip(0,1)
    return np.maximum(0.,m0+t*(c+t*d))


@dataclass(frozen=True)
class Envelope:
    pitch_mm: float
    chords: tuple
    shear_coefficients: tuple
    detailing_ceiling_kn: float

    @property
    def axial_range_kn(self):
        return (max(c[0,0] for c in self.chords),
                min(self.detailing_ceiling_kn,*(c[-1,6] for c in self.chords)))

    def limits(self, axial_kn):
        """Return (Vmax, Mmax) for a scalar or vector of admissible N."""
        n = np.asarray(axial_kn,float)
        lo,hi = self.axial_range_kn
        if not np.isfinite(n).all() or np.any((n<lo)|(n>hi)):
            raise ValueError("Axial force outside the section or detailing range")
        moment = np.minimum(*(_moment(c,n) for c in self.chords))
        a,b,fc = self.shear_coefficients
        ratio = np.maximum(n/fc,0.)
        alpha = np.maximum(0., np.minimum(np.minimum(1+ratio,1.25),2.5*(1-ratio)))
        crush = b*alpha
        cot = np.where(n < -1e-9,1.,np.sqrt(np.maximum(0.,crush/a-1)).clip(1.,2.5))
        shear = np.minimum(a*cot,crush/(cot+1/cot))/1000
        if not n.ndim:
            return float(shear),float(moment)
        return shear,moment

    def check(self,n,v,m):
        if not all(map(math.isfinite,(n,v,m))):
            raise ValueError("Non-finite section action")
        lo,hi = self.axial_range_kn
        if not lo<=n<=hi:
            return sections.SectionCheck(n,v,m,0.,0.,False)
        vs,ms = self.limits(n)
        return sections.SectionCheck(n,v,m,ms,vs,abs(v)<=vs+1e-9 and abs(m)<=ms+1e-9)

    def envelope(self, levels=101):
        """Closed signed N,V,M rings for inspection, not used for sizing."""
        if levels<3:
            raise ValueError("At least three axial levels required")
        lo,hi = self.axial_range_kn
        a,b,fc = self.shear_coefficients
        knots = [0., -1.0001e-9, fc/4, fc/2, fc]
        for ratio in (2.,7.25):
            alpha = ratio*a/b
            knots.extend([fc*(alpha-1),fc*(1-alpha/2.5)])
        n = np.unique(np.r_[np.linspace(lo,hi,levels),np.clip(knots,lo,hi)])
        v,m = self.limits(n)
        return np.stack([np.column_stack((n,i*v,j*m)) for i,j in
                         ((1,1),(1,-1),(-1,-1),(-1,1),(1,1))],axis=1)


@dataclass(frozen=True)
class Layout:
    trial: object
    geometry: dict
    anchorage_m: float
    shift_m: float
    main_kg_m: float
    steel_mm2: float
    envelopes: tuple

    @property
    def key(self):
        r = self.trial.rc_design
        return r.bar_count,r.bar_diameter_mm,2*r.shear_bar_radius_mm


@dataclass(frozen=True)
class Schedule:
    plain: object
    plain_surface: np.ndarray
    layouts: tuple
    signature: str

    @property
    def configurations(self):
        return {(*layout.key,env.pitch_mm):env for layout in self.layouts for env in layout.envelopes}


@lru_cache(maxsize=64)
def build(diameter, materials, design):
    """Prepare every detailing-valid pitch for each actual cage radius."""
    plain = sections.PlainSection(diameter, materials.concrete_grade,design.pile_construction_factor)
    saved = _read(diameter,materials,design)
    surface = saved["plain"] if saved else plain.envelope()
    surface.setflags(write=False)
    base = cages._SectionCase(models.PileData(diameter_m=diameter),materials,design)
    layouts = []
    for _,_,anch,shift,trial,geometry in cages._layouts(base,(0.,),0.):
        spec = trial.rc_design
        link = 2*spec.shear_bar_radius_mm
        pitches = [p for p in sorted(set(spec.optimiser_shear_spacings_mm),reverse=True)
                   if rc._transverse_detailing_ok(trial,spec.bar_diameter_mm,link,p,spec.shear_steel_grade)[0]]
        if not pitches:
            continue
        j = len(layouts)
        area = spec.bar_count*math.pi*(spec.bar_diameter_mm/2)**2
        fyd = materials.steel.yield_strength_mpa/materials.steel.material_factor
        if saved:
            chords = tuple(saved[f"curve_{j}_{axis}"] for axis in (0,1))
            for chord in chords:
                chord.setflags(write=False)
        else:
            section,mat = rc._section_and_material(trial)
            chords = tuple(_branch(rc.Section(shape="circle",diameter=section.diameter,
                        bars=section.bars.tolist(),resolution=spec.resolution,neutral_axis_deg=angle),mat)
                        for angle in (90.,90.+180./spec.bar_count))
        variants = []
        for i,pitch in enumerate(pitches):
            if saved:
                coeffs = tuple(saved[f"coeff_{j}_{i}"])
            else:
                case = replace(trial,rc_design=replace(spec,shear_spacing_mm=pitch))
                coeffs = rc._shear_coefficients(case,mat,geometry)
            variants.append(Envelope(pitch,chords,coeffs,area*fyd/100.))
        layouts.append(Layout(trial,geometry,anch,shift,
            spec.bar_count*cages._kg_per_m(spec.bar_diameter_mm),area,tuple(variants)))
    return Schedule(plain,surface,tuple(layouts),_signature(diameter,materials,design))


def structural_schedule(diameters, *, concrete_grade="C30/37",steel_grade="B500B",
        clear_cover_mm=70.,pile_construction_factor=1.1,
        main_bar_diameters_mm=(16,20,25,32,40),link_diameters_mm=(8,10,12,16),
        link_spacings_mm=(400,350,300,250,225,200,175,150,125),
        soil_stiffness_factor=0.8,max_workers=None):
    """Return schedules indexed by diameter in m. Each configuration key is
    (number of bars, main mm, link mm, pitch mm). No actions are required.
    """
    materials = models.MaterialSelection(concrete_grade=concrete_grade,steel_grade=steel_grade,
        main_bar_diameters_mm=tuple(main_bar_diameters_mm),shear_bar_diameters_mm=tuple(link_diameters_mm))
    design = models.RCDesignData(clear_cover_mm=clear_cover_mm,
        pile_construction_factor=pile_construction_factor,shear_reinforcement_type="links",
        shear_steel_grade=steel_grade,optimiser_shear_spacings_mm=tuple(link_spacings_mm))
    return {d:build(d,materials,design) for d in diameters}

def _signature(diameter,materials,design):
    """Reject obsolete saved curves after any model or input change."""
    import hashlib
    signature = hashlib.sha256(repr((float(diameter),materials,design)).encode())
    for module in (__file__,cages.__file__,rc.__file__,models.__file__,sections.__file__,
                   Path(rc.__file__).with_name("materials.py")):
        signature.update(Path(module).read_bytes())
    return signature.hexdigest()


def _archive(diameter):
    return Path(__file__).with_name("section_schedules") / f"D{1000*diameter:g}.npz"


def _read(diameter,materials,design):
    path = _archive(diameter)
    if not path.is_file():
        return {}
    with np.load(path,allow_pickle=False) as saved:
        if saved["signature"].item()!=_signature(diameter,materials,design):
            return {}
        return {name:saved[name] for name in saved.files if name.startswith(("curve","plain","coeff"))}


def export(diameters, **options):
    """Write numeric archives and a configuration index for the specified catalogue."""
    schedules = structural_schedule(diameters,**options)
    folder = Path(__file__).with_name("section_schedules")
    folder.mkdir(exist_ok=True)
    records = []
    for d,s in schedules.items():
        data = dict(signature=s.signature,plain=s.plain_surface)
        records.append((d,"plain",0,0,0,0,0,0,s.plain.axial_limit_kn,s.plain.check(0,0,0).shear_limit_kn,0,"plain"))
        for j,layout in enumerate(s.layouts):
            for axis,curve in enumerate(layout.envelopes[0].chords):
                data[f"curve_{j}_{axis}"] = curve
            for i,env in enumerate(layout.envelopes):
                key = f"surface_{j}_{i}"
                data[key] = env.envelope()
                data[f"coeff_{j}_{i}"] = np.asarray(env.shear_coefficients)
                v,m = env.limits(0.)
                records.append((d,"cage",*layout.key,env.pitch_mm,layout.steel_mm2,
                                *env.axial_range_kn,v,m,key))
        np.savez_compressed(_archive(d),**data)
    with (folder/"catalogue.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("diameter_m","section","bar_count","main_mm","link_mm","pitch_mm",
                         "As_mm2","N_min_kN","N_max_kN","V_at_N0_kN","M_at_N0_kNm","surface_key"))
        writer.writerows(records)
    return schedules


if __name__=="__main__":
    for d,s in export((.30,.45,.60,.75,.90)).items():
        print(f"{d*1000:g} mm, {len(s.configurations)} reinforced variants plus plain")
