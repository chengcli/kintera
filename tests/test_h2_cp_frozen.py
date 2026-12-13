"""use-h2-cp, h2-cp-mode: frozen -- the para fraction held at f_eq(T) = z_p/(z_p + 3 z_o).

A heat-capacity-only mode: frozen cp = f_eq cp_para + (1 - f_eq) cp_ortho, and energy, entropy,
VU->T, the UV equilibrium and the adiabat refuse it. A numpy rigid rotor is the reference.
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

TH, JMAX = 87.55, 40


def _rotor(T):
    """Per spin ensemble (para, ortho): z, cv_rot/R."""
    T = np.asarray(T, dtype=float)[:, None]
    J = np.arange(JMAX + 1.0)
    m = J * (J + 1.0)
    w = (2.0 * J + 1.0) * np.exp(-TH * m / T)
    out = []
    for par in (0, 1):
        ws, ms = w[:, J % 2 == par], m[J % 2 == par]
        z = ws.sum(1)
        a = (ws * ms).sum(1) / z
        out.append((z, (TH / T[:, 0]) ** 2 * ((ws * ms * ms).sum(1) / z - a * a)))
    return out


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
    # the ensemble cp are the para and ortho rigid-rotor sums, cp/R = 5/2 + cv_rot/R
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
