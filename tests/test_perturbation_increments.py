"""The perturbation form's kintera increments (docs/derivations/perturbation-form.md, lane 3).

Two promises, one test file (CANOE-74: the kintera PR carries its own FP32-against-FP64
test of the increments, including increments below one FP32 ulp of the totals):

  helpers    eval_const_cv_pressure_delta / eval_const_cv_temperature_delta on FP32
             perturbation inputs agree with the FP64 difference of totals to a few FP32
             ulps of the increment, also when the increment is below one FP32 ulp of the
             total; the FP32 difference of totals does not (the control).
  adjustment ThermoY.forward_increments returns the species increments of the
             saturation adjustment relative to the reference column: exactly zero at
             rest (closure (ii)), the dry row zero and the increments mass-neutral, and
             within a few FP32 ulps of the FP64 totals path for a perturbed column,
             including a vapor departure below one FP32 ulp of the reference vapor.
"""
import math

import pytest
import torch
from kintera import (ThermoOptions, ThermoY, eval_const_cv_pressure_delta,
                     eval_const_cv_temperature_delta)

torch.set_default_dtype(torch.float64)
EPS32 = torch.finfo(torch.float32).eps

# water vapor and its cloud over dry air; antoine in bar (NIST): p = 1e5 10^(A - B/(T+C)) Pa
YAML = """
reference-state: {Tref: 0., Pref: 1.e5}
species:
- {name: dry, composition: {N: 1.56, O: 0.42}, cv_R: 2.5}
- {name: H2O, composition: {H: 2, O: 1}, cv_R: 3.0, u0_R: 0.}
- {name: H2O(l), composition: {H: 2, O: 1}, cv_R: 9.0, u0_R: -5400.}
reactions:
- {equation: 'H2O <=> H2O(l)', type: nucleation, rate-constant: {formula: antoine, A: 5.11564, B: 1687.537, C: -42.98}}
"""
RGAS, MU_H2O = 8.314462618, 0.018015


def _svp(T):
    return 1.0e5 * 10.0 ** (5.11564 - 1687.537 / (T - 42.98))


def _th(tmp_path, solver="auto"):
    p = tmp_path / "h2o.yaml"
    p.write_text(YAML + "dynamics: {equation-of-state: {uv-solver: %s}}\n" % solver)
    return ThermoY(ThermoOptions.from_yaml(str(p)))


def _reference(th, n=8):
    """a column: T_h from 300 K to 279 K, dry 1.1 kg/m3, the lower half at 90 % of
    saturation without cloud, the upper half saturated with 1 g/m3 of cloud"""
    T = torch.linspace(300.0, 279.0, n)
    rho_sat = _svp(T) * MU_H2O / (RGAS * T)
    rows = torch.zeros(3, n)
    rows[0] = 1.1
    rows[1, : n // 2] = 0.9 * rho_sat[: n // 2]
    rows[1, n // 2:] = rho_sat[n // 2:]
    rows[2, n // 2:] = 1.0e-3
    rho = rows.sum(0)
    yfrac = rows[1:] / rho
    V = th.compute("DY->V", (rho, yfrac))
    e = th.compute("VT->U", (V, T))
    return rows, e, T


def _fp64_increments(th, rows, e, rows_ref, e_ref):
    """the FP64 totals path: adjust the state and the reference with forward, take the
    difference of the species rows, subtract the reference's own increment"""
    def adjusted(r, ee):
        rho = r.sum(0)
        y = (r[1:] / rho).clone()
        th.forward(rho, ee, y)
        return y * rho
    return (adjusted(rows, e) - rows[1:]) - (adjusted(rows_ref, e_ref) - rows_ref[1:])


# ---------------------------------------------------------------- helpers
def test_helpers_keep_fp32_digits_relative_to_the_increment():
    # Straka-like dry reference: Theta_h = p_h/(gamma-1), G_h = rho R, C_h = rho c_v
    th0 = torch.tensor([2.5e5, 1.6e5, 8.0e4])
    g0 = torch.tensor([287.0 * 1.16, 287.0 * 0.78, 287.0 * 0.41])
    c0 = torch.tensor([717.5 * 1.16, 717.5 * 0.78, 717.5 * 0.41])
    # increments: a few hundred Pa, a 0.5 % density change, and a sub-ulp row
    # (dthermal = 1e-3 J/m3 against Theta_h = 2.5e5, one FP32 ulp of which is ~0.03)
    dth = torch.tensor([3.0e2, -1.5e2, 1.0e-3])
    dg = torch.tensor([287.0 * 0.006, -287.0 * 0.004, 0.0])
    dc = torch.tensor([717.5 * 0.006, -717.5 * 0.004, 0.0])
    f32 = lambda t: t.to(torch.float32)
    dp64 = eval_const_cv_pressure_delta(th0, g0, c0, dth, dg, dc)
    dT64 = eval_const_cv_temperature_delta(th0, c0, dth, dc)
    # reference: the difference of totals in FP64
    p_tot = (th0 + dth) * (g0 + dg) / (c0 + dc)
    dp_ref = p_tot - th0 * g0 / c0
    dT_ref = (th0 + dth) / (c0 + dc) - th0 / c0
    assert torch.allclose(dp64, dp_ref, rtol=1e-12, atol=1e-9)
    assert torch.allclose(dT64, dT_ref, rtol=1e-12, atol=1e-12)
    # FP32 helpers on FP32 perturbation inputs: a few ulps of the increment scale
    dp32 = eval_const_cv_pressure_delta(f32(th0), f32(g0), f32(c0), f32(dth), f32(dg), f32(dc))
    dT32 = eval_const_cv_temperature_delta(f32(th0), f32(c0), f32(dth), f32(dc))
    scale_p = torch.maximum(torch.maximum(dth.abs() * g0, th0 * dg.abs()), th0 * g0 / c0 * dc.abs()) / c0
    scale_T = torch.maximum(dth.abs(), th0 / c0 * dc.abs()) / c0
    assert ((dp32.double() - dp_ref).abs() <= 8 * EPS32 * scale_p).all(), (dp32, dp_ref)
    assert ((dT32.double() - dT_ref).abs() <= 8 * EPS32 * scale_T).all(), (dT32, dT_ref)
    # the control: the same from FP32 totals loses the sub-ulp row entirely
    p_tot32 = (f32(th0) + f32(dth)) * (f32(g0) + f32(dg)) / (f32(c0) + f32(dc))
    dp_tot32 = p_tot32 - f32(th0) * f32(g0) / f32(c0)
    err_tot = (dp_tot32.double() - dp_ref).abs()
    assert err_tot[2] > 1000 * 8 * EPS32 * scale_p[2], (dp_tot32[2], dp_ref[2])


# ------------------------------------------------------------- adjustment
@pytest.mark.parametrize("solver", ["auto", "kkt"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("warm", [False, True])
def test_rest_column_returns_exactly_zero(tmp_path, solver, dtype, warm):
    th = _th(tmp_path, solver)
    rows, e, _ = _reference(th)
    zero_rows = torch.zeros_like(rows, dtype=dtype)
    zero_e = torch.zeros_like(e, dtype=dtype)
    first = th.forward_increments(rows, e, zero_rows, zero_e, warm)
    again = th.forward_increments(rows, e, zero_rows, zero_e, warm)
    assert first.dtype == dtype and first.shape == rows.shape
    assert torch.equal(first, torch.zeros_like(first)), first
    assert torch.equal(again, torch.zeros_like(again)), again
    # the reference column is not a fixed point of the solve in general (the partition
    # solver puts the vapor at the saturation of the solved T); closure (ii) removes
    # that increment, which is why the rest result above is exactly zero
    rho = rows.sum(0)
    y = (rows[1:] / rho).clone()
    th.forward(rho, e, y)
    own = y * rho - rows[1:]
    assert own.shape == rows[1:].shape  # recorded, not asserted zero: see the docstring


@pytest.mark.parametrize("solver", ["auto", "kkt"])
def test_perturbed_column_matches_the_fp64_totals_path(tmp_path, solver):
    th = _th(tmp_path, solver)
    th64 = _th(tmp_path, solver)
    rows, e, _ = _reference(th)
    # departures: warming by 400 J/m3, 2 % more vapor (the saturated half condenses),
    # and in cell 1 a vapor departure below one FP32 ulp of the reference vapor
    drho = torch.zeros_like(rows)
    drho[0] = 1.0e-2
    drho[1] = 0.02 * rows[1]
    drho[1, 1] = 1.0e-9 * rows[1, 1]
    de = torch.full_like(e, 400.0)
    inc_ref = _fp64_increments(th64, rows + drho, e + de, rows, e)
    for dtype in (torch.float32, torch.float64):
        th.reset_reference_increment()
        d32, e32 = drho.to(dtype), de.to(dtype)
        inc = th.forward_increments(rows, e, d32, e32)
        assert inc.dtype == dtype
        # the departures the solver actually saw are the exact upcasts of the stored ones
        inc_exact = _fp64_increments(th64, rows + d32.double(), e + e32.double(), rows, e)
        tol = 4 * EPS32 * inc_exact.abs() + 64 * torch.finfo(torch.float64).eps * rows[1:].abs()
        assert ((inc[1:].double() - inc_exact).abs() <= tol).all(), (inc[1:], inc_exact)
        # dry row zero; mass moves between vapor and cloud only
        assert torch.equal(inc[0], torch.zeros_like(inc[0]))
        assert (inc[1:].double().sum(0).abs() <= 64 * EPS32 * inc_exact.abs().max()).all()
    # the sub-ulp vapor departure in cell 1 (1e-9 of the reference vapor, below one FP32
    # ulp of it) survives the FP32 storage: the stored departure is nonzero in FP32 and the
    # FP64 path sees it exactly, whereas an FP32 total would have absorbed it
    d32 = drho.to(torch.float32)
    assert d32[1, 1] != 0.0
    assert (rows[1, 1].to(torch.float32) + d32[1, 1]) == rows[1, 1].to(torch.float32)
    assert inc_ref.shape == (2, rows.shape[1])
