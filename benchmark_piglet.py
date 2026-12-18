"""Reproduce the saved 15-pile vertical-only PIGLET case. No DLL required.

Inputs from SP Piglet/Piglet.out, pile layout, soil properties and cap load.
Reference reactions use the higher precision final cap-level summary.
"""
import numpy as np

if __package__:
    from .group_settlement import GroupPile, rigid_cap_settlement
else:
    from group_settlement import GroupPile, rigid_cap_settlement

# x (m), y (m), embedment (m), PIGLET reaction (kN)
REFERENCE = (
    (-2.4, -2.9, 19.67, 1499.2),
    (0, -2.9, 19.67, 1187.5),
    (2.1, -2.9, 19.17, 1484.1),
    (-2.9, -1.2, 19.17, 1104.3),
    (-1.1, -1.2, 19.17, 657),
    (0.7, -1.2, 19.17, 643.6),
    (2.5, -1.2, 20.17, 1218.7),
    (-3.4, 0.5, 19.67, 1227.6),
    (-1.1, 0.5, 19.67, 640.3),
    (0.7, 0.5, 19.67, 619),
    (2.5, 0.5, 17.67, 1069.4),
    (-3.8, 2.2, 20.17, 1759.6),
    (-1.1, 2.2, 20.67, 1169.4),
    (0.7, 2.2, 20.67, 1138.7),
    (2.5, 2.2, 18.67, 1549.5),
)
LOAD_KN = 16968.0
SETTLEMENT_MM = 9.768201


def benchmark():
    piles = [GroupPile(x, y, length, 0.6, 22770.0) for x, y, length, _ in REFERENCE]
    result = rigid_cap_settlement(
        piles, LOAD_KN, allow_rotation=False, g_surface_mpa=17.7, g_gradient_mpa_per_m=2.4,
        poisson=0.2, tip_to_base_ratio=1.0, group_radius_allowance_m=3.137,
    )
    ref = np.array([row[3] for row in REFERENCE])
    diff = np.array(result.reactions_kn) - ref
    relative = 100 * diff / ref
    print(f"Cap settlement (mm)   PIGLET {SETTLEMENT_MM:.6f}   Funnel {result.settlement_mm:.6f}"
          f"   difference {100*(result.settlement_mm/SETTLEMENT_MM-1):+.3f}%")
    print("Pile    PIGLET kN   Funnel kN    Delta kN   Delta %")
    for i, value in enumerate(result.reactions_kn):
        print(f"{i+1:4} {ref[i]:12.1f} {value:11.2f} {diff[i]:11.2f} {relative[i]:9.3f}")
    print(f"Sum  {ref.sum():12.1f} {sum(result.reactions_kn):11.2f}")
    print(f"MAE {np.mean(abs(diff)):.3f} kN   RMSE {np.sqrt(np.mean(diff**2)):.3f} kN"
          f"   MAPE {np.mean(abs(relative)):.3f}%")
    print(f"Pile 1 isolated flexibility {result.flexibility_mm_per_kn[0,0]:.8f} mm/kN"
          f"   influence radius {result.influence_radii_m[0]:.4f} m")
    return result


if __name__ == "__main__":
    benchmark()
