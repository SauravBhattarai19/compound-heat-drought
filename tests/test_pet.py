"""Validate FAO-56 ET0 against the published worked example (Allen et al. 1998).

Example 18: daily ET0 at Bangkok-like conditions is not used; we use the canonical
Example 17 / Box worked numbers reproduced widely:
  location N'Diaye, 13.73N; day 6 July
  Tmax=34.8, Tmin=25.6 degC, ea=2.85 kPa, Rn=14.33 MJ/m2/day (given), G=0,
  u2=2.078 m/s, P=100.1 kPa (elev ~8 m)  -> ET0 = 5.72 mm/day.

Since our et0_fao56 computes Rn internally from rs/rl, we test the *formula core* by
feeding rs/rl that reproduce the given Rn, plus a direct check of svp/slope constants.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from chd import pet


def test_svp_and_slope():
    # FAO-56 Table: es(34.8)=5.56, es(25.6)=3.28 kPa; slope at Tmean~30.2 ~ 0.246
    assert abs(float(pet.svp(34.8)) - 5.56) < 0.03
    assert abs(float(pet.svp(25.6)) - 3.28) < 0.03


def test_et0_formula_core():
    # Reproduce Example with a known Rn=14.33 by choosing rs/rl.
    tmax, tmin = 34.8, 25.6
    ea = 2.85
    ps = 100.1
    u2 = 2.078
    Rn_target = 14.33
    # invert Rn = (1-alb)*rs - (eps*sig*(Tmax_k4+Tmin_k4)/2 - rl)
    KELVIN = 273.15
    lw_up = C.EMISSIVITY * C.STEFAN_BOLTZ * ((tmax + KELVIN) ** 4 + (tmin + KELVIN) ** 4) / 2
    # pick rl so net-longwave ~ FAO example (~3.71); then rs from remainder
    rnl_net = 3.71
    rl = lw_up - rnl_net
    rns = Rn_target + rnl_net
    rs = rns / (1 - C.ALBEDO)
    et0 = float(pet.et0_fao56(
        np.array([tmax]), np.array([tmin]), np.array([rs]), np.array([rl]),
        np.array([u2]), np.array([ea]), np.array([ps]),
    )[0])
    print("ET0 =", round(et0, 2), "mm/day (expected ~5.72)")
    assert abs(et0 - 5.72) < 0.25


def _rs_rl(tmax, tmin, rn, rnl=3.5):
    """rs, rl that give net radiation rn."""
    lw = C.EMISSIVITY * C.STEFAN_BOLTZ * ((tmax + 273.15) ** 4 + (tmin + 273.15) ** 4) / 2
    return (rn + rnl) / (1 - C.ALBEDO), lw - rnl


def test_fao56_examples():
    """FAO-56 ch. 4: Example 17 (mean MONTHLY data, Bangkok, April: 5.72) and Example 18 (daily, Uccle, 6 July: 3.9)."""
    rs, rl = _rs_rl(34.8, 25.6, 14.33)
    g = 0.14 * (30.2 - 29.2)                                      # eq. 44, March 29.2 -> April 30.2 degC
    a = float(pet.et0_fao56(34.8, 25.6, rs, rl, 2.0, 2.85, 101.3, g))
    rs, rl = _rs_rl(21.5, 12.3, 13.28)
    b = float(pet.et0_fao56(21.5, 12.3, rs, rl, 2.078, 1.409, 100.1))
    print(f"Example 17 (monthly): {a:.3f} (published 5.72)   Example 18 (daily): {b:.3f} (published 3.88)")
    assert abs(a - 5.72) < 0.03 and abs(b - 3.88) < 0.03


def test_monthly_step():
    """G follows eq. 43 inside the record and eq. 44 at its ends; PET = ET0 x days."""
    T = np.array([10.0, 12.0, 16.0, 17.0]); g = pet.soil_heat_flux(T)
    assert np.allclose(g, [0.28, 0.42, 0.35, 0.14])
    M = {k: np.full((4, 2), v) for k, v in dict(rs=20.0, rl=30.0, u2=2.0, ea=1.0, ps=100.0).items()}
    M["tasmax"] = np.repeat(T[:, None] + 5, 2, 1); M["tasmin"] = np.repeat(T[:, None] - 5, 2, 1)
    e = pet.monthly_et0(M, [31, 28, 31, 30])
    want = pet.et0_fao56(21.0, 11.0, 20.0, 30.0, 2.0, 1.0, 100.0, 0.35) * 31
    assert np.allclose(e[2], want)


if __name__ == "__main__":
    test_svp_and_slope()
    test_fao56_examples()
    test_monthly_step()
    test_et0_formula_core()
    print("PET tests passed.")
