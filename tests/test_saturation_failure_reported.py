"""A cell the saturation adjustment leaves unadjusted must be reported on every device.

ThermoY.forward marks such a cell with diag < 0, and when the caller passes no diag (as a
dynamical core does) the only report is a TORCH_WARN. The warning is issued on CPU only, so on
CUDA the same failure passes in silence. max-iter = 1 makes a strongly supersaturated NH4SH
cell fail deterministically.
"""
import pytest
import torch
from kintera import ThermoOptions, ThermoY

torch.set_default_dtype(torch.float64)

CARD = """reference-state: {Tref: 300., Pref: 1.e5}
dynamics: {equation-of-state: {max-iter: 1}}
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
# NH4SH 150x supersaturated, no cloud yet (test_saturation_adjustment_nh4sh.py, first cell)
CELL = (208.72174072916363, 0.8801790168247441, 5.279766354738258e-04, 1.428311049569326e-02,
        1.0099328092205351e-07, 0.)

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _thermo(tmp_path):
    (path := tmp_path / "nh4sh.yaml").write_text(CARD)
    return ThermoY(ThermoOptions.from_yaml(str(path)))


def _state(th, device):
    temp, rho, *y = torch.tensor([CELL], device=device).t()
    yfrac = torch.stack(y)
    intEng = th.compute("VT->U", [th.compute("DY->V", [rho, yfrac]), temp])
    return rho, intEng, yfrac


@pytest.mark.parametrize("device", DEVICES)
def test_unadjusted_cell_is_reported(tmp_path, capfd, device):
    (path := tmp_path / "nh4sh.yaml").write_text(CARD)
    th = ThermoY(ThermoOptions.from_yaml(str(path)))
    th.to(torch.device(device))
    temp, rho, *y = torch.tensor([CELL], device=device).t()
    yfrac = torch.stack(y)
    intEng = th.compute("VT->U", [th.compute("DY->V", [rho, yfrac]), temp])

    diag = torch.zeros(1, 1, device=device)
    th.forward(rho, intEng, yfrac.clone(), False, diag)
    assert diag[0, 0] < 0, f"max-iter 1 must leave this cell unadjusted, diag = {diag.item()}"
    assert th.take_saturation_adjustment_failures() == 1
    assert th.take_saturation_adjustment_failures() == 0

    # no diag, as a dynamical core calls it. CPU warns inside the call.
    # CUDA keeps the count on the device until take().
    capfd.readouterr()
    th.forward(rho, intEng, yfrac.clone(), False)
    err = capfd.readouterr().err
    if device == "cpu":
        assert "saturation adjustment failed" in err
    else:
        assert "saturation adjustment failed" not in err
    assert th.take_saturation_adjustment_failures() == 1, (
        f"{device}: an unadjusted cell was not reported"
    )
    assert th.take_saturation_adjustment_failures() == 0


@pytest.mark.parametrize("device", DEVICES)
def test_inference_mode_does_not_poison_later_forwards(tmp_path, device):
    th = _thermo(tmp_path)
    th.to(torch.device(device))
    rho, intEng, yfrac = _state(th, device)
    with torch.inference_mode():
        th.forward(rho, intEng, yfrac.clone(), False)
    th.forward(rho, intEng, yfrac.clone(), False)
    assert th.take_saturation_adjustment_failures() == 2


@pytest.mark.parametrize("device", DEVICES)
def test_clone_does_not_share_the_failure_count(tmp_path, device):
    th = _thermo(tmp_path)
    th.to(torch.device(device))
    rho, intEng, yfrac = _state(th, device)
    th.forward(rho, intEng, yfrac.clone(), False)
    cloned = th.clone()
    th.forward(rho, intEng, yfrac.clone(), False)
    cloned.forward(rho, intEng, yfrac.clone(), False)
    # The pre-clone failure stays with the original. Each post-clone failure
    # stays with the module that ran it.
    assert th.take_saturation_adjustment_failures() == 2
    assert cloned.take_saturation_adjustment_failures() == 1


@pytest.mark.parametrize("device", DEVICES)
def test_take_reads_the_one_counter(tmp_path, device):
    """K5: the count lives in failures() only, so reset_failures() and
    consume_failures() also clear what take_saturation_adjustment_failures()
    returns (before K5 a separate nfail_ kept it)."""
    th = _thermo(tmp_path)
    th.to(torch.device(device))
    rho, intEng, yfrac = _state(th, device)
    th.forward(rho, intEng, yfrac.clone(), False)
    th.reset_failures()
    assert th.take_saturation_adjustment_failures() == 0

    th.forward(rho, intEng, yfrac.clone(), False)
    out = torch.zeros((), dtype=torch.bool, device=device)
    th.consume_failures(out)
    assert bool(out)
    assert th.take_saturation_adjustment_failures() == 0

    th.forward(rho, intEng, yfrac.clone(), False)
    assert th.take_saturation_adjustment_failures() == 1
    assert th.failures().cpu()[0].item() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA work list")
@pytest.mark.parametrize("max_iter", [1, 40])
def test_cuda_selective_uv_preserves_per_cell_results(tmp_path, max_iter):
    """Compare a packed batch to the identical cells solved in short batches."""
    path = tmp_path / "selective.yaml"
    path.write_text(CARD.replace("max-iter: 1", f"max-iter: {max_iter}"))
    cells = torch.tensor([CELL] * 513, device="cuda", dtype=torch.float64)
    cells[:, 2:] = 0.
    cells[::113, 2:] = torch.tensor(CELL[2:], device="cuda", dtype=cells.dtype)

    def sequence(batch):
        th = ThermoY(ThermoOptions.from_yaml(str(path)).uv_solver("kkt"))
        th.to(torch.device("cuda"))
        temp, rho, *fractions = batch.t()
        y0 = torch.stack(fractions)
        result = []
        for i, initial in enumerate((y0, torch.zeros_like(y0), y0)):
            y = initial.clone()
            v = th.compute("DY->V", [rho, y])
            energy = th.compute("VT->U", [v, temp])
            diag = torch.empty_like(rho[:, None])
            gain = th.forward(rho, energy, y, i > 0, diag)
            order, count = th.snapshot_active_set(th.make_active_set_storage())
            failed = int((diag < 0).sum())
            assert th.take_saturation_adjustment_failures() == failed
            expected = int((initial[0] > 0).sum()) if max_iter == 1 else 0
            assert failed == expected
            for x in (y.t(), diag, gain, order, count):
                result.append(x.reshape(len(batch), -1).clone())
        return result

    small = [sequence(part) for part in cells.split(128)]
    for whole, parts in zip(sequence(cells), zip(*small)):
        assert torch.equal(whole, torch.cat(parts))
