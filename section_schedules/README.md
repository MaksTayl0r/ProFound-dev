# Funnel structural schedules

Use `structural_schedule.structural_schedule(diameters)` with diameters in metres. Both group and individual design prepare the schedule before sizing. Prebuilt files cover 300, 450, 600, 750 and 900 mm piles with C30/37 concrete, B500B bars and links, 70 mm clear cover and a 1.1 pile factor. The model checks single perimeter cages and individual circular links. The default main bar diameters are 16, 20, 25, 32 and 40 mm. Link diameters are 8, 10, 12 and 16 mm. Candidate pitches are 125, 150, 175, 200, 225, 250, 300, 350 and 400 mm.

```python
from structural_schedule import structural_schedule

schedule = structural_schedule([0.45, 0.60])
# Seven H16 longitudinal bars, H8 circular links at 225 mm
case = schedule[0.45].configurations[7, 16, 8, 225]
print(case.axial_range_kn)
print(case.limits(50))         # V resistance in kN, M resistance in kNm
print(case.check(50, 60, 30))  # N, V, M in kN, kN, kNm
```

Compression is positive. The section calculation takes the lower moment resistance of the two existing bar orientations, through a bar and between bars. It uses the current EC2 parabola-rectangle fibre model with 72 subdivisions. Each branch is stored as quadratic segments between material transitions. The shear model uses the current circular Orr geometry and 0.77d lever arm. For a given N it checks V and M independently. This is a section model, with no additional V-M interaction beyond that model. Plain concrete retains its direct compressed-area calculation.

The catalogue lists configurations passing Funnel's existing detailing checks. The optimiser checks the load-dependent steel minimum, anchorage, shear shift, cage length and toe clearance for the actual pile. Project-specific detailing and code review remain necessary.

Each row of `catalogue.csv` supplies a surface_key in the corresponding diameter archive. For example, `numpy.load("section_schedules/D450.npz", allow_pickle=False)["plain"]` gives the plain section surface. The columns of each perimeter ring are N, V and M. These sampled surfaces are for inspection. Design uses the stored curve coefficients at the actual axial load. The geometry and modelling inputs must match the saved model fingerprint. Changes cause an in-memory rebuild. Run `python structural_schedule.py` from Funnel to refresh the default files. Calling `export(diameters, **options)` replaces the index and saved archives for those diameters.
