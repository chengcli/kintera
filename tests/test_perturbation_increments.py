"""The perturbation form's kintera increments (docs/derivations/perturbation-form.md, lane 3).

One test per promise (CANOE-74: the kintera PR carries its own FP32-against-FP64 test of
the increments, including increments below one FP32 ulp of the totals); the solver, dtype,
start and call variants are parameters of those tests:

  test_increments_match_fp64_difference   eval_const_cv_pressure_delta and
      eval_const_cv_temperature_delta on FP32 perturbation inputs agree with the FP64
      difference of totals to a few FP32 ulps of the increment, also for a row whose
      increment is below one FP32 ulp of the total.
  test_reference_column_returns_zero      ThermoY.forward_increments returns exactly
      zero species increments on the reference column itself (closure (ii)), for the
      partition (auto) and kkt solvers, FP32 and FP64 departures, cold and warm starts,
      on the first and the second call.
  test_perturbed_column_matches_fp64      a perturbed column gives increments within a few
      FP32 ulps of the FP64 totals path, with the dry row exactly zero, vapor + cloud
      mass-neutral, cells the solve leaves alone exactly zero (its round-off included), and
      a vapor departure below one FP32 ulp of the reference vapor, alone in a saturated
      cell, seen by the solve (kept, not lost), and a NaN departure returned as NaN.
  test_unequilibrated_reference_refused_then_equilibrated   a reference that is not the
      solve's fixed point is refused with the reason named; after equilibrate_reference it
      is accepted (dry row and cell mass kept), re-equilibrates within the bound, and is
      exactly zero at rest in both dtypes, on a shallow and on a deep cold-top column; the
      cached reference is matched by value, so rows rewritten through .data are refused,
      and keyed on the solver, so a kkt-accepted column is refused after a switch to auto.
  test_reference_cache_hit_inside_cuda_graph_capture   after the setup call outside
      capture, a second forward_increments call on the same reference tensors is captured
      in a CUDA graph and replayed, returning exact zero (kintera#169: the cache-hit test
      must not read back to the host); inside capture a cloned reference (same values,
      other storage) is refused with the reason named, outside capture it is still
      matched by value, and that eager hit re-registers the clone so a capture on it
      then succeeds (the most recent call outside capture decides); an in-place write
      into the registered tensors (version counter) and a fresh tensor are refused
      inside capture, and an eager call after restoring the values re-registers; an
      inference-mode reference is refused inside capture; reset_reference_increment
      releases the registration.

The FP32 difference of totals as a control (how far it misses the sub-ulp row) is review
evidence and lives in the PR body, not here.
"""
import pytest
import torch
import kintera
from kintera import (ThermoOptions, ThermoY, eval_const_cv_pressure_delta,
                     eval_const_cv_temperature_delta)

torch.set_default_dtype(torch.float64)
EPS32 = torch.finfo(torch.float32).eps
EPS64 = torch.finfo(torch.float64).eps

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
SOLVERS = ["auto", "kkt"]
DTYPES = [torch.float32, torch.float64]
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _svp(T):
    return 1.0e5 * 10.0 ** (5.11564 - 1687.537 / (T - 42.98))


def _th(tmp_path, solver, device="cpu"):
    p = tmp_path / f"h2o_{solver}.yaml"
    p.write_text(YAML + "dynamics: {equation-of-state: {uv-solver: %s}}\n" % solver)
    th = ThermoY(ThermoOptions.from_yaml(str(p)))
    th.to(torch.device(device))
    return th


def _reference(th, n=8, device="cpu", deep=False):
    """a column: T_h from 300 K to 279 K, dry 1.1 kg/m3, the lower half at 90 % of
    saturation without cloud, the upper half saturated with 1 g/m3 of cloud; deep:
    32 cells from 300 K to 200 K, dry density falling from 1.1 to 0.1 kg/m3,
    saturated with 0.1 g/m3 of cloud in every cell (the Bryan-like cold top: the
    vapor row is a trace of 1e-5 of the cell density there)"""
    if deep:
        n = 32
        T = torch.linspace(300.0, 200.0, n, device=device)
        rows = torch.zeros(3, n, device=device)
        rows[0] = 1.1 * torch.exp(torch.linspace(0.0, -2.4, n, device=device))
        rows[1] = _svp(T) * MU_H2O / (RGAS * T)
        rows[2] = 1.0e-4
        rho = rows.sum(0)
        V = th.compute("DY->V", (rho, rows[1:] / rho))
        return rows, th.compute("VT->U", (V, T))
    T = torch.linspace(300.0, 279.0, n, device=device)
    rho_sat = _svp(T) * MU_H2O / (RGAS * T)
    rows = torch.zeros(3, n, device=device)
    rows[0] = 1.1
    rows[1, : n // 2] = 0.9 * rho_sat[: n // 2]
    rows[1, n // 2:] = rho_sat[n // 2:]
    rows[2, n // 2:] = 1.0e-3
    rho = rows.sum(0)
    V = th.compute("DY->V", (rho, rows[1:] / rho))
    return rows, th.compute("VT->U", (V, T))


def _fp64_increments(th, rows, e, rows_ref, e_ref):
    """the FP64 totals path: adjust the state and the reference with forward, take the
    difference of the species rows, subtract the reference's own increment"""
    def adjusted(r, ee):
        rho = r.sum(0)
        y = (r[1:] / rho).clone()
        th.forward(rho, ee, y)
        return y * rho
    return (adjusted(rows, e) - rows[1:]) - (adjusted(rows_ref, e_ref) - rows_ref[1:])


# Straka-like dry reference rows (Theta_h = p_h/(gamma-1), G_h = rho R, C_h = rho c_v) and
# three increments: a few hundred Pa, a 0.5 % density change, and a sub-ulp row (dthermal =
# 1e-3 J/m3 against Theta_h = 2.5e5, one FP32 ulp of which is about 0.03)
@pytest.mark.parametrize("row", [0, 1, 2])
def test_increments_match_fp64_difference(row):
    th0 = torch.tensor([2.5e5, 1.6e5, 8.0e4])[row]
    g0 = torch.tensor([287.0 * 1.16, 287.0 * 0.78, 287.0 * 0.41])[row]
    c0 = torch.tensor([717.5 * 1.16, 717.5 * 0.78, 717.5 * 0.41])[row]
    dth = torch.tensor([3.0e2, -1.5e2, 1.0e-3])[row]
    dg = torch.tensor([287.0 * 0.006, -287.0 * 0.004, 0.0])[row]
    dc = torch.tensor([717.5 * 0.006, -717.5 * 0.004, 0.0])[row]
    f32 = lambda t: t.to(torch.float32)
    # the FP64 difference of totals is the reference
    dp_ref = (th0 + dth) * (g0 + dg) / (c0 + dc) - th0 * g0 / c0
    dT_ref = (th0 + dth) / (c0 + dc) - th0 / c0
    assert torch.allclose(eval_const_cv_pressure_delta(th0, g0, c0, dth, dg, dc), dp_ref, rtol=1e-12, atol=1e-9)
    assert torch.allclose(eval_const_cv_temperature_delta(th0, c0, dth, dc), dT_ref, rtol=1e-12, atol=1e-12)
    # FP32 helpers on FP32 inputs: a few ulps of the increment scale, not of the total
    dp32 = eval_const_cv_pressure_delta(f32(th0), f32(g0), f32(c0), f32(dth), f32(dg), f32(dc))
    dT32 = eval_const_cv_temperature_delta(f32(th0), f32(c0), f32(dth), f32(dc))
    scale_p = max(abs(dth) * g0, th0 * abs(dg), th0 * g0 / c0 * abs(dc)) / c0
    scale_T = max(abs(dth), th0 / c0 * abs(dc)) / c0
    assert abs(dp32.double() - dp_ref) <= 8 * EPS32 * scale_p, (dp32, dp_ref)
    assert abs(dT32.double() - dT_ref) <= 8 * EPS32 * scale_T, (dT32, dT_ref)


def test_species_form_has_no_cancelling_products():
    """CANOE-137: the per-species overload forms the composition share of the pressure
    increment as thermal0/cv0 sum_s drho_s sum_t rho0_t (g_s c_t - g_t c_s): exactly zero
    for one species (the summed form's thermal0 dgas - p0 dcv cancels two totals-scale
    products instead, CANOE-134), and at relative round-off for a dry-air + vapor mixture"""
    f32 = lambda t: t.to(torch.float32)
    # one species, Straka-like: the sub-ulp row (dthermal 1e-3 against thermal0 2.5e5)
    g, c = torch.tensor([287.0]), torch.tensor([717.5])
    rho0 = torch.full((1, 4), 1.16)
    drho = torch.tensor([[0.05, -0.03, 0.001, 0.0]])
    thermal0 = torch.full((4,), 2.5e5)
    dthermal = torch.tensor([3.0e2, -1.5e2, 1.0e-3, 0.0])
    gas0, cv0 = (rho0 * g.view(1, 1)).sum(0), (rho0 * c.view(1, 1)).sum(0)
    dgas, dcv = (drho * g.view(1, 1)).sum(0), (drho * c.view(1, 1)).sum(0)
    # the FP64 difference of totals from the FP64 species inputs (FP32 sums are not exactly
    # consistent, gas0/cv0 != g/c, and would carry a composition term of their own)
    expected = (thermal0 + dthermal) * (gas0 + dgas) / (cv0 + dcv) - thermal0 * gas0 / cv0
    # the FP32 sums as the function forms them from the FP32 species inputs
    gas0_32, cv0_32 = (f32(rho0) * f32(g).view(1, 1)).sum(0), (f32(rho0) * f32(c).view(1, 1)).sum(0)
    dgas_32, dcv_32 = (f32(drho) * f32(g).view(1, 1)).sum(0), (f32(drho) * f32(c).view(1, 1)).sum(0)
    dp32 = eval_const_cv_pressure_delta(f32(thermal0), cv0_32, f32(dthermal), f32(drho), f32(rho0), f32(g), f32(c))
    six32 = eval_const_cv_pressure_delta(f32(thermal0), gas0_32, cv0_32, f32(dthermal), dgas_32, dcv_32)
    assert dp32.dtype == torch.float32
    assert torch.equal(dp32, f32(dthermal) * (gas0_32 + dgas_32) / (cv0_32 + dcv_32))
    bound = 8 * EPS32 * expected.abs()
    assert ((dp32.double() - expected).abs() <= bound).all(), (dp32, expected)
    assert (six32.double() - expected).abs()[2] > bound[2], (six32, expected)
    # dry air + water vapor: a real composition term, at relative round-off
    g, c = torch.tensor([287.0, 461.5]), torch.tensor([717.5, 1384.5])
    rho0 = torch.tensor([[1.1, 1.1, 1.1], [0.01, 0.01, 0.01]])
    drho = torch.tensor([[0.05, -0.03, 0.001], [0.001, -0.0005, 0.0002]])
    thermal0 = torch.full((3,), 2.5e5)
    dthermal = torch.tensor([3.0e2, -1.5e2, 1.0e-3])
    gas0, cv0 = (rho0 * g.view(2, 1)).sum(0), (rho0 * c.view(2, 1)).sum(0)
    dgas, dcv = (drho * g.view(2, 1)).sum(0), (drho * c.view(2, 1)).sum(0)
    expected = (thermal0 + dthermal) * (gas0 + dgas) / (cv0 + dcv) - thermal0 * gas0 / cv0
    assert torch.allclose(eval_const_cv_pressure_delta(thermal0, cv0, dthermal, drho, rho0, g, c), expected, rtol=1e-11, atol=1e-9)
    dp32 = eval_const_cv_pressure_delta(f32(thermal0), f32(cv0), f32(dthermal), f32(drho), f32(rho0), f32(g), f32(c))
    coef = g.view(2, 1) * c.view(1, 2) - g.view(1, 2) * c.view(2, 1)
    composition = (drho * torch.tensordot(coef, rho0, dims=([1], [0]))).sum(0)
    scale = ((dthermal * (gas0 + dgas)).abs() + (thermal0 / cv0 * composition).abs()) / (cv0 + dcv)
    assert ((dp32.double() - expected).abs() <= 8 * EPS32 * scale).all(), (dp32, expected)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("warm", [False, True])
@pytest.mark.parametrize("device", DEVICES)
def test_reference_column_returns_zero(tmp_path, solver, dtype, warm, device):
    th = _th(tmp_path, solver, device)
    rows, e = _reference(th, device=device)
    zero_rows = torch.zeros_like(rows, dtype=dtype)
    zero_e = torch.zeros_like(e, dtype=dtype)
    for call in ("first", "second"):
        inc = th.forward_increments(rows, e, zero_rows, zero_e, warm)
        assert inc.dtype == dtype and inc.shape == rows.shape
        assert torch.equal(inc, torch.zeros_like(inc)), (call, inc)
    # a solve-mode change refreshes the cached reference increment: still exact zero
    th.solve_mode = kintera.SolveMode.fixed
    inc = th.forward_increments(rows, e, zero_rows, zero_e, warm)
    assert torch.equal(inc, torch.zeros_like(inc)), ("after a solve-mode change", inc)
    # a reference held as inference tensors (no version counter) is matched by value
    with torch.inference_mode():
        rows_i, e_i = rows.clone(), e.clone()
    inc = th.forward_increments(rows_i, e_i, zero_rows, zero_e, warm)
    assert torch.equal(inc, torch.zeros_like(inc)), ("inference-mode reference", inc)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph capture needs a GPU")
@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_reference_cache_hit_inside_cuda_graph_capture(tmp_path, solver, dtype):
    th = _th(tmp_path, solver, "cuda")
    rows, e = _reference(th, device="cuda")
    zero_rows = torch.zeros_like(rows, dtype=dtype)
    zero_e = torch.zeros_like(e, dtype=dtype)
    zeros = torch.zeros_like(rows, dtype=dtype)
    # the setup call, outside capture: fills the cache and runs the bound check
    assert torch.equal(th.forward_increments(rows, e, zero_rows, zero_e), zeros)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):  # warm-up on the capture stream, as a captured segment does
        for _ in range(2):
            th.forward_increments(rows, e, zero_rows, zero_e)
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        inc = th.forward_increments(rows, e, zero_rows, zero_e)
    inc.fill_(1.0)  # the replay rewrites the captured output
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(inc, zeros), ("captured and replayed", inc)
    # a cloned reference inside capture: same values, other storage, refused with the reason
    rows_c, e_c = rows.clone(), e.clone()
    graph2 = torch.cuda.CUDAGraph()
    message = None
    with torch.cuda.stream(side):
        graph2.capture_begin()
        try:
            th.forward_increments(rows_c, e_c, zero_rows, zero_e)
        except RuntimeError as err:
            message = str(err)
        finally:
            try:
                graph2.capture_end()
            except RuntimeError:
                pass  # the capture is invalidated by the refusal
    torch.cuda.synchronize()
    assert message is not None and "outside capture" in message, message
    # outside capture the clone is matched by value, as before, and that eager hit
    # re-registers the clone's storage: a capture on the clone now succeeds
    assert torch.equal(th.forward_increments(rows_c, e_c, zero_rows, zero_e), zeros)
    graph3 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph3, stream=side):
        inc_c = th.forward_increments(rows_c, e_c, zero_rows, zero_e)
    inc_c.fill_(1.0)
    graph3.replay()
    torch.cuda.synchronize()
    assert torch.equal(inc_c, zeros), ("captured on the re-registered clone", inc_c)
    # an in-place write into the registered tensors after the eager call (the version
    # counter moves): a capture on them is refused, not served from the stale cache
    rows_c.mul_(1.3)
    message = None
    with torch.cuda.stream(side):
        graph4 = torch.cuda.CUDAGraph()
        graph4.capture_begin()
        try:
            th.forward_increments(rows_c, e_c, zero_rows, zero_e)
        except RuntimeError as err:
            message = str(err)
        finally:
            try:
                graph4.capture_end()
            except RuntimeError:
                pass
    torch.cuda.synchronize()
    assert message is not None and "written in place" in message, message
    # a fresh unequilibrated tensor cannot take the registered storage's address
    # while the registration holds a reference to it: refused inside capture too
    fresh = rows * 1.3
    message = None
    with torch.cuda.stream(side):
        graph5 = torch.cuda.CUDAGraph()
        graph5.capture_begin()
        try:
            th.forward_increments(fresh, e_c, zero_rows, zero_e)
        except RuntimeError as err:
            message = str(err)
        finally:
            try:
                graph5.capture_end()
            except RuntimeError:
                pass
    torch.cuda.synchronize()
    assert message is not None and "outside capture" in message, message
    # restoring the values in place and one eager call re-registers the tensors
    rows_c.copy_(rows)
    assert torch.equal(th.forward_increments(rows_c, e_c, zero_rows, zero_e), zeros)
    graph6 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph6, stream=side):
        inc_r = th.forward_increments(rows_c, e_c, zero_rows, zero_e)
    inc_r.fill_(1.0)
    graph6.replay()
    torch.cuda.synchronize()
    assert torch.equal(inc_r, zeros), ("captured after the in-place restore", inc_r)
    # an inference-mode reference carries no version counter: matched by value outside
    # capture as before, refused inside capture (a write under inference mode after the
    # registration would go unseen)
    with torch.inference_mode():
        rows_i, e_i = rows.clone(), e.clone()
    assert torch.equal(th.forward_increments(rows_i, e_i, zero_rows, zero_e), zeros)
    message = None
    with torch.cuda.stream(side):
        graph7 = torch.cuda.CUDAGraph()
        graph7.capture_begin()
        try:
            th.forward_increments(rows_i, e_i, zero_rows, zero_e)
        except RuntimeError as err:
            message = str(err)
        finally:
            try:
                graph7.capture_end()
            except RuntimeError:
                pass
    torch.cuda.synchronize()
    assert message is not None and "inference tensor" in message, message
    # reset drops the cache and the registered tensors: the next call re-evaluates
    th.reset_reference_increment()
    assert torch.equal(th.forward_increments(rows, e, zero_rows, zero_e), zeros)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", DEVICES)
def test_perturbed_column_matches_fp64(tmp_path, solver, dtype, device):
    th = _th(tmp_path, solver, device)
    th64 = _th(tmp_path, solver, device)
    rows, e = _reference(th, device=device)
    # departures: warming by 400 J/m3 and 1 % more dry air (which cools the mixture),
    # 2 % more vapor in the saturated upper half (it condenses), 30 % less vapor in the
    # unsaturated lower half (it stays unsaturated: the solve leaves those cells alone)
    n = rows.shape[1]
    drho = torch.zeros_like(rows)
    drho[0] = 1.0e-2
    drho[1, n // 2:] = 0.02 * rows[1, n // 2:]
    drho[1, : n // 2] = -0.3 * rows[1, : n // 2]
    de = torch.full_like(e, 400.0)
    d_s, e_s = drho.to(dtype), de.to(dtype)
    inc = th.forward_increments(rows, e, d_s, e_s)
    assert inc.dtype == dtype
    # the departures the solver saw are the exact upcasts of the stored ones
    inc_ref = _fp64_increments(th64, rows + d_s.double(), e + e_s.double(), rows, e)
    tol = 4 * EPS32 * inc_ref.abs() + 64 * EPS64 * rows[1:].abs()
    assert ((inc[1:].double() - inc_ref).abs() <= tol).all(), (inc[1:], inc_ref)
    assert torch.equal(inc[0], torch.zeros_like(inc[0]))  # the dry row never moves
    assert (inc[1:].double().sum(0).abs() <= 64 * EPS32 * inc_ref.abs().max()).all()  # mass-neutral
    # cells the solve leaves alone (the unsaturated lower half) come back exactly zero,
    # the solve's own round-off included: the stored departure is kept as it is
    assert torch.equal(inc[:, : n // 2], torch.zeros_like(inc[:, : n // 2])), inc[:, : n // 2]
    # a vapor departure below one FP32 ulp of the reference vapor, alone in a saturated
    # cell with no other departure anywhere, is seen by the solve: the excess condenses and
    # the returned increment follows it (auto: between 10 % and 100 % of it, the latent heat
    # raising the saturation; kkt may return 0 inside its dead zone below ~7e-11 kg/m3),
    # while every other cell stays exactly zero
    d_sub = (1.0e-9 * rows[1, n - 1]).to(dtype)
    assert (rows[1, n - 1].to(torch.float32) + d_sub.float()) == rows[1, n - 1].to(torch.float32)
    d_only = torch.zeros_like(d_s)
    d_only[1, n - 1] = d_sub
    inc_only = th.forward_increments(rows, e, d_only, torch.zeros_like(e_s))
    assert torch.equal(inc_only[:, : n - 1], torch.zeros_like(inc_only[:, : n - 1])), inc_only
    got, d = inc_only[1, n - 1].double(), d_sub.double()
    if solver == "auto":
        assert -d <= got <= -0.1 * d, (got, d)
    else:
        assert -d <= got <= 0.0, (got, d)
    # a NaN departure comes back as NaN, never as a silent zero
    d_nan = d_s.clone()
    d_nan[1, n - 1] = float("nan")
    inc_nan = th.forward_increments(rows, e, d_nan, e_s)
    assert torch.isnan(inc_nan[1:, n - 1]).all() and inc_nan[0, n - 1] == 0.0, inc_nan[:, n - 1]


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("column", ["shallow", "deep"])
def test_unequilibrated_reference_refused_then_equilibrated(tmp_path, solver, device, column):
    """CANOE-79 setup rule: a reference whose own adjustment is a real change (here
    the saturated cells supersaturated by 30 %) is refused with the reason named; the
    same reference equilibrated once with the same solve is accepted, keeps the
    dry row and the cell mass, re-equilibrates within the bound (the solve's
    fixed-point noise, measured on the shallow and on the deep cold-top column),
    and returns exact zero at rest in both dtypes"""
    th = _th(tmp_path, solver, device)
    rows, e = _reference(th, device=device, deep=column == "deep")
    n = rows.shape[1]
    sat = slice(0, n) if column == "deep" else slice(n // 2, n)
    rows[1, sat] *= 1.3
    with pytest.raises(RuntimeError, match="not equilibrated"):
        th.forward_increments(rows, e, torch.zeros_like(rows), torch.zeros_like(e))
    eq = th.equilibrate_reference(rows, e)
    assert eq.dtype == torch.float64 and eq.shape == rows.shape
    assert torch.equal(eq[0], rows[0])  # the dry row is never moved
    assert ((eq.sum(0) - rows.sum(0)).abs() <= 8 * EPS64 * rows.sum(0)).all()  # cell mass kept
    assert (eq[1, sat] < rows[1, sat]).all()  # the excess vapor condensed
    # the solve's own fixed-point noise on the equilibrated column stays under the bound
    noise = ((th.equilibrate_reference(eq, e) - eq).abs() / eq.sum(0)).max().item()
    print(f"\nre-equilibration noise {column} {solver} {device}: {noise:.3e} of rho (bound {kintera.reference_increment_bound:.3e})")
    assert noise <= kintera.reference_increment_bound, noise
    for dtype in DTYPES:
        inc = th.forward_increments(eq, e, torch.zeros_like(eq, dtype=dtype),
                                    torch.zeros_like(e, dtype=dtype))
        assert torch.equal(inc, torch.zeros_like(inc)), (dtype, inc)
    # the cache is matched by value, not by tensor identity: writing the unequilibrated
    # rows into the accepted tensor through .data (no version bump) is seen, and refused
    eq.data.copy_(rows)
    with pytest.raises(RuntimeError, match="not equilibrated"):
        th.forward_increments(eq, e, torch.zeros_like(eq), torch.zeros_like(e))
    # the cache is keyed on the solver: a column kkt accepts (a 1e-8 relative
    # supersaturation inside its dead zone) is refused once the module switches to the
    # partition solve, instead of riding on the kkt cache past the refusal
    if solver == "kkt":
        th2 = _th(tmp_path, "kkt", device)
        rows2, e2 = _reference(th2, device=device, deep=column == "deep")
        eq2 = th2.equilibrate_reference(rows2, e2)
        eq2[1, sat] *= 1.0 + 1.0e-8
        inc = th2.forward_increments(eq2, e2, torch.zeros_like(eq2), torch.zeros_like(e2))
        assert torch.equal(inc, torch.zeros_like(inc)), inc
        th2.options.uv_solver("auto")
        with pytest.raises(RuntimeError, match="not equilibrated"):
            th2.forward_increments(eq2, e2, torch.zeros_like(eq2), torch.zeros_like(e2))
