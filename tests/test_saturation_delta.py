"""The saturation adjustment in departure form (CANOE-83, option B of snapy
docs/derivations/perturbation-form.md): ThermoY.saturation_increments solves in the
dtype of the stored departures. The FP64 solve on the exact upcast of the same
departures (forward_increments, option A) is the reference throughout.

  test_fp32_matches_fp64_solve    FP32 increments within a few FP32 ulps of the
      perturbation, not of the totals, over condensing, evaporating, cloud-exhausting
      and subsaturated cells; vapor + cloud exactly neutral; other rows exactly zero.
  test_rest_is_exact_zero         zero departures return exact zero, FP32 and FP64.
  test_sub_ulp_and_nan            an excess below one ulp of the vapor total condenses;
      a NaN departure comes back as NaN and is counted as a failed cell.
  test_refusals                   a reference that is unequilibrated, has negative
      vapor or cloud, or on which the solve does not converge, and curves or networks
      without a departure form are refused with the reason named; a state with a small
      negative cloud is not.
  test_cuda_graph_capture         captured and replayed, equal to the eager call.
"""
import pytest
import torch
from kintera import ThermoOptions, ThermoY

EPS32 = torch.finfo(torch.float32).eps
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
CURVES = {
    "h2o_bryan": "{formula: h2o_bryan}",
    "ideal": "{formula: ideal, T3: 273.16, P3: 611.7, beta: 24.845, gamma: 4.986009}",
    "antoine": "{formula: antoine, A: 5.11564, B: 1687.537, C: -42.98}",
}
# the species of snapy's examples/bryan.yaml
YAML = """
reference-state: {Tref: 0., Pref: 1.e5}
species:
- {name: dry, composition: {O: 0.4200039819342909, N: 1.560014790041652, Ar: 0.01}, cv_R: 2.5}
- {name: H2O, composition: {H: 2, O: 1}, cv_R: 3.08424, u0_R: 0.}
- {name: H2O(l), composition: {H: 2, O: 1}, cv_R: 9.070249, u0_R: -6778.6962}
reactions:
- {equation: 'H2O <=> H2O(l)', type: nucleation, rate-constant: %s}
"""


def _th(tmp_path, curve="h2o_bryan", device="cpu"):
    p = tmp_path / f"{curve}.yaml"
    p.write_text(YAML % CURVES[curve])
    th = ThermoY(ThermoOptions.from_yaml(str(p)))
    th.to(torch.device(device))
    return th


def _case(th, device, nz=64, nx=256):
    """a Bryan-like column (290 K to 230 K; cloudy, with a quarter of the levels at 80 %
    humidity without cloud) and FP32 departures of a bubble: up to 2 K, 1 % of the dry
    density and 0.5 g/kg of water, some cells with nearly all the cloud removed"""
    f8 = dict(dtype=torch.float64, device=device)
    T = torch.linspace(290.0, 230.0, nz, **f8)
    rows = torch.zeros(3, nz, **f8)
    rows[0] = 1.18 * torch.exp(torch.linspace(0.0, -1.0, nz, **f8))
    rows[1] = 0.0196 * rows[0]  # above saturation: the solve sets vapor and cloud
    rho = rows.sum(0)
    e = th.compute("VT->U", (th.compute("DY->V", (rho, rows[1:] / rho)), T))
    rows = th.equilibrate_reference(rows, e)
    T = th.compute("VU->T", (rows.T.contiguous(), e))
    dry = torch.arange(nz, device=device) % 4 == 3
    rows[1] = torch.where(dry, 0.8 * rows[1], rows[1])
    rows[2] = torch.where(dry, 0.0 * rows[2], rows[2])
    e = th.compute("VT->U", (rows.T.contiguous(), T))
    rows, e = rows.unsqueeze(-1).expand(3, nz, nx).clone(), e.unsqueeze(-1).expand(nz, nx).clone()
    rows = th.equilibrate_reference(rows, e)
    gen = torch.Generator().manual_seed(83)
    r = 2.0 * torch.rand(5, nz, nx, dtype=torch.float64, generator=gen).to(device) - 1.0
    drho = torch.stack((1.0e-2 * r[0] * rows[0], 5.0e-4 * r[1], 5.0e-4 * r[2].abs()))
    drho[2] = torch.where(r[4] > 0.8, -0.999 * rows[2], drho[2])
    cv = th.cv0.to(device).view(3, 1, 1)
    eh = th.u0.to(device).view(3, 1, 1) + cv * T.view(-1, 1)
    de = (drho * eh).sum(0) + 2.0 * r[3] * (rows * cv).sum(0)
    return rows, e, drho.float(), de.float(), eh


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("curve", list(CURVES))
def test_fp32_matches_fp64_solve(tmp_path, curve, device):
    th = _th(tmp_path, curve, device)
    rows, e, drho, de, eh = _case(th, device)
    want = th.forward_increments(rows, e, drho.double(), de.double())
    ref = th.saturation_reference(rows, e)
    got = th.saturation_increments(ref.float(), drho, de)
    assert got.dtype == torch.float32 and th.take_saturation_adjustment_failures() == 0
    # every regime is exercised
    after = rows[2] + drho[2].double() + want[2]
    assert (want[2] > 0).any() and (want[2] < 0).any() and (want[2] == 0).any()
    assert ((want[2] < 0) & (after.abs() < 1e-12)).any()
    # the scale of the round-off: the departures, and the cloud a cell can lose
    heat = (de.double().abs() + (drho.double() * eh).abs().sum(0)) / ref[1]
    scale = ref[2].abs() + drho[1:].double().abs().sum(0) + rows[2] + 0.1 * ref[3] * heat
    err = (got[1:].double() - want[1:]).abs()
    print(f"\n{curve} {device}: max error {err.max():.2e} kg/m^3, largest transfer {want.abs().max():.2e}")
    assert (err <= 8 * EPS32 * scale).all(), (err / scale).max() / EPS32
    assert torch.equal(got[1], -got[2]) and got[0].count_nonzero() == 0
    # in FP64 the two solves agree: the residual has the same root
    got64 = th.saturation_increments(ref, drho.double(), de.double())
    assert (got64 - want).abs().max() <= 1e-13


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_rest_is_exact_zero(tmp_path, dtype, device):
    th = _th(tmp_path, device=device)
    rows, e, drho, de, _ = _case(th, device)
    ref = th.saturation_reference(rows, e).to(dtype)
    inc = th.saturation_increments(ref, torch.zeros_like(drho, dtype=dtype), torch.zeros_like(de, dtype=dtype))
    assert inc.count_nonzero() == 0


@pytest.mark.parametrize("device", DEVICES)
def test_sub_ulp_and_nan(tmp_path, device):
    th = _th(tmp_path, device=device)
    rows, e, drho, de, _ = _case(th, device)
    ref = th.saturation_reference(rows, e).float()
    drho.zero_(), de.zero_()
    drho[1, 0, 0] = 1.0e-9 * rows[1, 0, 0]
    assert rows[1, 0, 0].float() + drho[1, 0, 0] == rows[1, 0, 0].float()
    inc = th.saturation_increments(ref, drho, de)
    want = th.forward_increments(rows, e, drho, de)
    assert inc[2, 0, 0] > 0 and abs(inc[2, 0, 0] / want[2, 0, 0] - 1) < 1e-3
    assert inc.count_nonzero() == 2
    drho[1, 1, 1] = float("nan")
    inc = th.saturation_increments(ref, drho, de)
    assert inc[1:, 1, 1].isnan().all() and inc.isnan().sum() == 2
    assert th.take_saturation_adjustment_failures() == 1


@pytest.mark.parametrize("device", DEVICES)
def test_refusals(tmp_path, device):
    th = _th(tmp_path, device=device)
    rows, e, drho, de, _ = _case(th, device)
    bad = rows.clone()
    bad[1] *= 1.01
    with pytest.raises(RuntimeError, match="not equilibrated"):
        th.saturation_reference(bad, e)
    with pytest.raises(RuntimeError, match="dtype of drho"):
        th.saturation_increments(th.saturation_reference(rows, e), drho, de)
    # dry air, vapor, cloud, temperature of one cell, all refused by forward_increments
    cells = {"no convergence": (1.0, 12.58027901157983, 0.0, 338.0, "did not converge"),
             "negative cloud": (1.0, 5.0e-3, -1.0e-9, 290.0, "negative vapor or cloud"),
             "negative vapor": (1.0, -1.0e-9, 0.0, 290.0, "negative vapor or cloud")}
    accepted = []
    for name, (*cell, T, reason) in cells.items():
        r = torch.tensor(cell, dtype=torch.float64, device=device).view(3, 1)
        q = th.compute("VT->U", (r.T.contiguous(), torch.full_like(r[0], T)))
        with pytest.raises(RuntimeError, match="not equilibrated"):
            th.forward_increments(r, q, 0.0 * r, 0.0 * q)
        try:
            th.saturation_reference(r, q)
            accepted.append(name)
        except RuntimeError as err:
            assert reason in str(err), (name, str(err))
    assert not accepted, f"references accepted: {accepted}"
    # the state may hold a small negative cloud: kept, no water added
    ref = th.saturation_reference(rows, e).float()
    drho.zero_(), de.zero_()
    drho[2] = torch.where(rows[2] == 0, -1.0e-10, 0.0)
    assert (drho[2] < 0).any() and th.saturation_increments(ref, drho, de).count_nonzero() == 0
    CURVES["h2o_ideal"] = "{formula: h2o_ideal}"  # two branches: no single departure form
    th = _th(tmp_path, "h2o_ideal", device)
    del CURVES["h2o_ideal"]
    with pytest.raises(RuntimeError, match="no departure form for h2o_ideal"):
        th.saturation_reference(rows, e)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph capture needs a GPU")
def test_cuda_graph_capture(tmp_path):
    th = _th(tmp_path, device="cuda")
    rows, e, drho, de, _ = _case(th, "cuda")
    ref = th.saturation_reference(rows, e).float()
    want = th.saturation_increments(ref, drho, de).clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        inc = th.saturation_increments(ref, drho, de)
    inc.fill_(1.0)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(inc, want)
