"""use-h2-cp, h2-cp-mode: frozen -- the para fraction held at f_eq(T) = z_p/(z_p + 3 z_o).

A heat-capacity-only mode: frozen cp = f_eq cp_para + (1 - f_eq) cp_ortho, and energy, entropy,
VU->T, the UV equilibrium and the adiabat refuse it. The reference is a numpy sum over the measured
levels (Salumbides et al. 2011, arXiv:1107.3802, Table II X(J); J > 16 from a B0/D0/H0 fit).
Each probe runs in its own interpreter: kintera's species registry is global.
"""

import subprocess
import sys

import numpy as np
import pytest

CARD = """
reference-state: {Tref: 300.0, Pref: 1.0e5, use-h2-cp: true, h2-cp-mode: frozen}
species:
- {name: H2, composition: {H: 2}, cv_R: 2.5}
"""

UV = CARD + """- {name: NH3, composition: {N: 1, H: 3}, cv_R: 2.5, u0_R: 0.}
- {name: NH3(c), composition: {N: 1, H: 3}, cv_R: 9.0, u0_R: -5520.}
reactions:
- {equation: 'NH3 <=> NH3(c)', type: nucleation, rate-constant: {formula: nh3_ideal}}
"""

XJ = [0.0, 118.48684, 354.3733, 705.5189, 1168.7982, 1740.1895, 2414.898, 3187.472, 4051.943,
      5001.963, 6030.921, 7132.066, 8298.600, 9523.794, 10801.008, 12123.83, 13485.99]  # cm^-1
J = np.arange(41.0)
X = J * (J + 1.0)
E_K = 1.438776877 * np.where(J <= 16, np.r_[XJ, np.zeros(24)],
                             X * (5.9222792414e+01 - X * (4.2868152019e-02 - X * 2.7348350299e-05)))


def _rotor(T):
    """Per spin ensemble (para, ortho): z, cv_rot/R."""
    T = np.asarray(T, dtype=float)[:, None]
    w = (2.0 * J + 1.0) * np.exp(-E_K / T)
    out = []
    for par in (0, 1):
        ws, es = w[:, J % 2 == par], E_K[J % 2 == par]
        z = ws.sum(1)
        a = (ws * es).sum(1) / z
        out.append((z, ((ws * es * es).sum(1) / z - a * a) / T[:, 0] ** 2))
    return out


def test_measured_h2_levels():
    import torch
    from kintera import h2_para_eq

    f = h2_para_eq(torch.tensor([20.0, 50.0, 80.0, 170.0], dtype=torch.float64)).tolist()
    # at 20 K f_eq = 1 / (1 + 9 exp(-E(J=1)/kT)); J >= 2 shift E(J=1) by < 1e-9 K
    assert abs(20.0 * np.log(9.0 * f[0] / (1.0 - f[0])) - 170.476) < 5e-4
    np.testing.assert_allclose(f[1:], [0.77074, 0.48554, 0.27136], rtol=0, atol=1e-5)


MIX = r"""
import json, sys, torch
torch.set_default_dtype(torch.float64)
from kintera import ThermoX, ThermoOptions, constants, h2_cp_ortho, h2_cp_para
T = torch.tensor(json.loads(sys.argv[2]))
tx = ThermoX(ThermoOptions.from_yaml(sys.argv[1]))
cp = tx.compute("TV->cp", (T, torch.ones(len(T), 1))) / constants.Rgas
print(json.dumps([x.tolist() for x in (cp, h2_cp_para(T), h2_cp_ortho(T))]))
"""


def test_frozen_cp_mixes_para_and_ortho(tmp_path):
    import json

    card = tmp_path / "h2_frozen.yaml"
    card.write_text(CARD)
    T = np.arange(20.0, 1001.0, 5.0)
    res = subprocess.run([sys.executable, "-c", MIX, str(card), json.dumps(T.tolist())],
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stderr[-2000:]
    cp, cpp, cpo = map(np.array, json.loads(res.stdout.strip().splitlines()[-1]))
    (zp, cvp), (zo, cvo) = _rotor(T)
    # the ensemble cp are the para and ortho level sums, cp/R = 5/2 + cv_rot/R
    np.testing.assert_allclose(cpp, 2.5 + cvp, rtol=1e-10)
    np.testing.assert_allclose(cpo, 2.5 + cvo, rtol=1e-10)
    f = zp / (zp + 3.0 * zo)
    np.testing.assert_allclose(cp, f * cpp + (1 - f) * cpo, rtol=1e-12)


REFUSED = {
    "e": 'ty.compute("VT->U", (V, T))',
    "s": 'tx.compute("TPV->S", (T, 1e5 * torch.ones(4), torch.ones(4, 1)))',
    "VU->T": 'ty.compute("VU->T", (V, 1e5 * torch.ones(4)))',
    "adiabat": 'tx.extrapolate_dlnp(T.clone(), 1e5 * torch.ones(4), torch.ones(4, 1), -0.01)',
    "UV": 'ty.forward(rho, U, y)',  # U from the same card in normal mode
}
REFUSE = r"""
import sys, tempfile, torch
torch.set_default_dtype(torch.float64)
from kintera import ThermoX, ThermoY, ThermoOptions
def opts(mode):
    f = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False)
    f.write(sys.argv[2].replace("h2-cp-mode: frozen", "h2-cp-mode: " + mode)); f.close()
    return ThermoOptions.from_yaml(f.name)
T = torch.linspace(40.0, 70.0, 4)
op = opts(sys.argv[4]); ty, tx = ThermoY(op), ThermoX(op)
V = torch.ones(4, 1) / ty.inv_mu[0]
if sys.argv[1] == "UV":
    rho, y = torch.full((4,), 0.1), torch.zeros(2, 4); y[0] = 1e-4
    U = ThermoY(opts("normal")).compute("VT->U", (ty.compute("DY->V", (rho, y)), T))
try:
    exec(sys.argv[3])
except RuntimeError as err:
    print("REFUSED:", str(err).splitlines()[0]); sys.exit(0)
print("NOT REFUSED")
"""


@pytest.mark.parametrize("path", sorted(REFUSED))
def test_frozen_refuses_energy_and_entropy(path):
    card = UV if path == "UV" else CARD
    res = subprocess.run([sys.executable, "-c", REFUSE, path, card, REFUSED[path], "frozen"],
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stderr[-2000:]
    assert "REFUSED: h2-cp-mode frozen is a heat-capacity-only mode" in res.stdout, (
        res.stdout[-500:], res.stderr[-500:])
