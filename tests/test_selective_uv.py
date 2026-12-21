"""CUDA UV selection must preserve the cellwise KKT solve across replays."""
import pytest
import torch

from kintera import SolveMode, ThermoOptions, ThermoY

CARD = """reference-state: {Tref: 300., Pref: 1.e5}
dynamics: {equation-of-state: {uv-solver: kkt, max-iter: 40, ftol: 1.e-4}}
species:
  - {name: dry, composition: {H: 1.5, He: 0.15}, cv_R: 2.5}
  - {name: NH3, composition: {N: 1, H: 3}, cv_R: 2.5, u0_R: 0.}
  - {name: H2S, composition: {H: 2, S: 1}, cv_R: 2.5, u0_R: 0.}
  - {name: NH3(s), composition: {N: 1, H: 3}, cv_R: 9.6, u0_R: -5520.}
  - {name: NH4SH(s), composition: {N: 1, H: 5, S: 1}, cv_R: 9.6, u0_R: -1.2e4}
reactions:
  - {equation: NH3 <=> NH3(s), type: nucleation, rate-constant: {formula: nh3_ideal}}
  - {equation: NH3 + H2S <=> NH4SH(s), type: nucleation, rate-constant: {formula: nh3_h2s_lewis}}
"""


def _sequence(path, rho, replay=False):
    th = ThermoY(ThermoOptions.from_yaml(str(path)))
    th.to(device=rho.device, dtype=rho.dtype)
    th.solve_mode = SolveMode.fixed
    th.prepare(rho)
    energy = torch.empty_like(rho)
    y = rho.new_empty((4, *rho.T.shape)).transpose(1, 2)
    guard = rho.new_full((*rho.T.shape, 2), -7.).transpose(0, 1)
    diag = guard[..., :1]
    temp = torch.full_like(rho, 210.)
    dense = torch.ones_like(rho, dtype=torch.bool)
    # The column index also identifies the mixed population in each row slice.
    mixed = (torch.arange(rho.size(1), device=rho.device) % 7 == 2).expand_as(rho)
    # The dense bypass must also preserve the warm start for inactive cells.
    # On this grid 122 of 128 samples are active, above the 116-cell cutoff.
    mostly_dense = dense.clone()
    mostly_dense[:, :3] = False
    storage = th.make_active_set_storage()
    if replay:
        assert all(not t.is_contiguous() for t in (rho, energy, y, diag))
        y.zero_()
        energy.copy_(th.compute("VT->U", [th.compute("DY->V", [rho, y]), temp]))
        th.snapshot_active_set(storage)
        th.forward(rho, energy, y, True, diag)
        th.restore_active_set(storage)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            gain = th.forward(rho, energy, y, True, diag)

    results = []
    for active in (dense, mixed, ~dense, mostly_dense, dense):
        y.zero_()
        # At 210 K these partial pressures jointly supersaturate NH4SH.
        y[0] = active.to(rho.dtype) * 5.e-4
        y[1] = y[0] * 0.5
        v = th.compute("DY->V", [rho, y])
        energy.copy_(th.compute("VT->U", [v, temp]))
        diag.fill_(-1.)
        if replay:
            graph.replay()
        else:
            gain = th.forward(rho, energy, y, True, diag)
        order, count = th.snapshot_active_set(storage)
        assert torch.equal(diag[..., 0] > 1, active)
        assert torch.equal(y[3] > 0, active)
        assert (guard[..., 1] == -7.).all()
        for x in (y.movedim(0, -1), diag, gain, order, count):
            results.append(x.clone())
    assert not th.failures().any()
    return results


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("replay", [False, True], ids=["eager", "replay"])
def test_uv_selection_strided_graph(tmp_path, dtype, replay):
    path = tmp_path / "selective.yaml"
    path.write_text(CARD)
    rho = torch.linspace(0.9, 1.1, 67 * 65, dtype=dtype, device="cuda").view(67, 65).T
    # 201 cells at most per reference call. Keep each batch's warm history.
    small = [_sequence(path, rows.contiguous()) for rows in rho.split(3)]
    expected = [torch.cat(parts) for parts in zip(*small)]
    actual = _sequence(path, rho, replay)
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want, rtol=0, atol=0)
