"""use-h2-cp, h2-cp-mode: frozen -- the para fraction held at f_eq(T) = z_p/(z_p + 3 z_o).

Each spin ensemble is internally equilibrated and there is no ortho/para conversion heat, so
cp_frozen lies between normal (f = 1/4) and equilibrium. Frozen is a heat-capacity-only mode:
energy, entropy, VU->T, the UV equilibrium and the adiabat refuse it. kintera.h2_cp_para and
kintera.h2_cp_ortho give the two ensemble heat capacities.
A numpy copy of the rigid rotor (theta 87.55 K, J <= 40) is the reference.

Each ortho/para mode runs in its own interpreter: kintera's species registry is global.
"""

import json
import subprocess
import sys

import numpy as np
import pytest

CARD = """
reference-state: {Tref: 300.0, Pref: 1.0e5, use-h2-cp: true, h2-cp-mode: %s}
species:
- {name: H2, composition: {H: 2}, cv_R: 2.5}
"""

# cp/R of pure H2
PROBE = r"""
import json, sys, torch
torch.set_default_dtype(torch.float64)
from kintera import ThermoX, ThermoOptions, constants
tx = ThermoX(ThermoOptions.from_yaml(sys.argv[1]))
T = torch.tensor(json.loads(sys.argv[2]))
print(json.dumps({"cp": (tx.compute("TV->cp", (T, torch.ones(len(T), 1))) / constants.Rgas).tolist()}))
"""

TH, JMAX, T0 = 87.55, 40, 300.0


def _rotor(T, fp=None):
    """Reference: para/ortho <m>, var(m), ln z; f_eq(T); returns per-ensemble arrays."""
    T = np.atleast_1d(np.asarray(T, dtype=float))[:, None]
    J = np.arange(JMAX + 1.0)
    m = J * (J + 1.0)
    w = (2.0 * J + 1.0) * np.exp(-TH * m / T)
    out = []
    for par in (0, 1):
        ws = w[:, J % 2 == par]
        ms = m[J % 2 == par]
        z = ws.sum(1)
        a = (ws * ms).sum(1) / z
        out.append((z, a, (ws * ms * ms).sum(1) / z - a * a))
    return out


def f_eq(T):
    (zp, _, _), (zo, _, _) = _rotor(T)
    return zp / (zp + 3.0 * zo)


def ref(T, fp):
    """cp/R of the mix at para fraction fp (as h2_rotation.h)."""
    T = np.atleast_1d(np.asarray(T, dtype=float))
    (_, _, vp), (_, _, vo) = _rotor(T)
    return 2.5 + (TH / T) ** 2 * (fp * vp + (1 - fp) * vo)


def _probe(tmp_path, mode, temps):
    card = tmp_path / ("h2_%s.yaml" % mode)
    card.write_text(CARD % mode)
    res = subprocess.run([sys.executable, "-c", PROBE, str(card), json.dumps(list(temps))],
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stderr[-2000:]
    got = json.loads(res.stdout.strip().splitlines()[-1])
    return {k: np.array(v) for k, v in got.items()}


def test_frozen_mode_is_accepted(tmp_path):
    from kintera import ThermoOptions

    card = tmp_path / "h2_frozen.yaml"
    card.write_text(CARD % "frozen")
    ThermoOptions.from_yaml(str(card))  # main: "Invalid h2-cp-mode 'frozen'"


def test_frozen_limits(tmp_path):
    hi, lo = [500.0, 1000.0], [20.0, 25.0, 30.0]
    fr = _probe(tmp_path, "frozen", hi + lo)
    nm = _probe(tmp_path, "normal", hi)
    # high T: f_eq -> 1/4, normal-mode cp (rtol 1e-7; frozen - normal is 1.2e-8 at 500 K)
    np.testing.assert_allclose(fr["cp"][:2], nm["cp"], rtol=1e-7, atol=0)
    # low T: f_eq -> 1, pure-para cp; absolute tolerance 1e-5 x the para rotational cp peak
    grid = np.arange(5.0, 1001.0)
    atol = 1e-5 * (ref(grid, 1.0) - 2.5).max()  # peak 1.4653 at 173 K
    para = ref(lo, 1.0)
    np.testing.assert_allclose(fr["cp"][2:], para, rtol=0, atol=atol)
    assert abs(ref(30.0, 0.25)[0] - para[-1]) > atol  # normal mode would fail at 30 K


def test_conversion_term_is_nonnegative(tmp_path):
    T = np.arange(20.0, 500.25, 0.5)
    d = _probe(tmp_path, "equilibrium", T)["cp"] - _probe(tmp_path, "frozen", T)["cp"]
    assert (d >= 0).all(), (T[d < 0], d[d < 0])
    # = (theta/T)^2 f (1 - f) (<m>_o - <m>_p)^2, the between-ensemble variance
    (_, ap, _), (_, ao, _) = _rotor(T)
    f = f_eq(T)
    np.testing.assert_allclose(d, (TH / T) ** 2 * f * (1 - f) * (ao - ap) ** 2,
                               rtol=1e-8, atol=1e-12)


def test_frozen_cp_mixes_para_and_ortho(tmp_path):
    import torch
    from kintera import h2_cp_ortho, h2_cp_para

    T = np.arange(20.0, 1001.0, 5.0)
    cpp = h2_cp_para(torch.tensor(T, dtype=torch.float64)).numpy()
    cpo = h2_cp_ortho(torch.tensor(T, dtype=torch.float64)).numpy()
    np.testing.assert_allclose(cpp, ref(T, 1.0), rtol=1e-10)
    np.testing.assert_allclose(cpo, ref(T, 0.0), rtol=1e-10)
    f = f_eq(T)
    np.testing.assert_allclose(_probe(tmp_path, "frozen", T)["cp"], f * cpp + (1 - f) * cpo,
                               rtol=1e-12)


UV = """
reference-state: {Tref: 300., Pref: 1.e5, use-h2-cp: true, h2-cp-mode: frozen}
species:
- {name: H2, composition: {H: 2}, cv_R: 2.5}
- {name: NH3, composition: {N: 1, H: 3}, cv_R: 2.5, u0_R: 0.}
- {name: NH3(c), composition: {N: 1, H: 3}, cv_R: 9.0, u0_R: -5520.}
reactions:
- {equation: 'NH3 <=> NH3(c)', type: nucleation, rate-constant: {formula: nh3_ideal}}
"""

# each path that needs the H2 energy or entropy; the UV state is built from VT->U of the
# same species in normal mode, so only forward() itself is on trial
REFUSED = {
    "e": 'ty.compute("VT->U", (V, T))',
    "s": 'tx.compute("TPV->S", (T, 1e5 * torch.ones(4), torch.ones(4, 1)))',
    "VU->T": 'ty.compute("VU->T", (V, 1e5 * torch.ones(4)))',
    "adiabat": 'tx.extrapolate_dlnp(T.clone(), 1e5 * torch.ones(4), torch.ones(4, 1), -0.01)',
    "UV": 'uv.forward(rho, U, y)',
}
REFUSE_PROBE = r"""
import sys, tempfile, torch
torch.set_default_dtype(torch.float64)
from kintera import ThermoX, ThermoY, ThermoOptions
def opts(card, mode="frozen"):
    f = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False)
    f.write(card.replace("h2-cp-mode: frozen", "h2-cp-mode: " + mode)); f.close()
    return ThermoOptions.from_yaml(f.name)
T = torch.linspace(40.0, 70.0, 4)
if sys.argv[1] == "UV":
    uv = ThermoY(opts(sys.argv[3]))
    rho, y = torch.full((4,), 0.1), torch.zeros(2, 4); y[0] = 1e-4
    U = ThermoY(opts(sys.argv[3], "normal")).compute("VT->U", (uv.compute("DY->V", (rho, y)), T))
else:
    op = opts(sys.argv[2]); ty, tx = ThermoY(op), ThermoX(op)
    V = torch.ones(4, 1) / ty.inv_mu[0]
try:
    exec(sys.argv[4])
except RuntimeError as err:
    print("REFUSED:", str(err).splitlines()[0]); sys.exit(0)
print("NOT REFUSED")
"""


@pytest.mark.parametrize("path", sorted(REFUSED))
def test_frozen_refuses_energy_and_entropy(path):
    res = subprocess.run([sys.executable, "-c", REFUSE_PROBE, path, CARD % "frozen", UV,
                          REFUSED[path]], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr[-2000:]
    assert "REFUSED: h2-cp-mode frozen is a heat-capacity-only mode" in res.stdout, (
        res.stdout[-500:], res.stderr[-500:])
