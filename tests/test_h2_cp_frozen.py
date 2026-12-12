"""use-h2-cp, h2-cp-mode: frozen -- the para fraction held at f_eq(T) = z_p/(z_p + 3 z_o).

Each spin ensemble is internally equilibrated and there is no ortho/para conversion heat, so
cp_frozen lies between normal (f = 1/4) and equilibrium. e and s are those of the mix at fixed f,
evaluated with f = f_eq(T) at both T and 300 K: cv is de/dT at fixed f, not along T.
A numpy copy of the rigid rotor (theta 87.55 K, J <= 40) is the reference.

Each ortho/para mode runs in its own interpreter: kintera's species registry is global.
"""

import json
import subprocess
import sys

import numpy as np

CARD = """
reference-state: {Tref: 300.0, Pref: 1.0e5, use-h2-cp: true, h2-cp-mode: %s}
species:
- {name: H2, composition: {H: 2}, cv_R: 2.5}
"""

# cp/R, (U(T) - U(300 K))/(n R) and (S(T) - S(300 K))/(n R) of pure H2 at 1 bar
PROBE = r"""
import json, sys, torch
torch.set_default_dtype(torch.float64)
from kintera import ThermoX, ThermoY, ThermoOptions
op = ThermoOptions.from_yaml(sys.argv[1]); th, tx = ThermoY(op), ThermoX(op)
R = 8.314462618
T = torch.tensor(json.loads(sys.argv[2]) + [300.0])
n = torch.ones(len(T), 1)
cp = tx.compute("TV->cp", (T, n)) / R
U = th.compute("VT->U", (n / th.inv_mu[0], T)).flatten() / R  # V: kg/m^3
S = tx.compute("TPV->S", (T, 1e5 * torch.ones(len(T)), n)) / R
print(json.dumps({"cp": cp[:-1].tolist(), "e": (U - U[-1])[:-1].tolist(),
                  "s": (S - S[-1])[:-1].tolist()}))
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
    """cp/R, e/R, s/R of the fixed-fp mix, relative to 300 K (as h2_rotation.h)."""
    T = np.atleast_1d(np.asarray(T, dtype=float))

    def mix(t):
        (zp, ap, vp), (zo, ao, vo) = _rotor(t)
        tt = np.atleast_1d(t)
        m1 = fp * ap + (1 - fp) * ao
        cv = (TH / tt) ** 2 * (fp * vp + (1 - fp) * vo)
        s = fp * (np.log(zp) + TH * ap / tt) + (1 - fp) * (np.log(zo) + TH * ao / tt)
        return m1, cv, s

    m, cv, s = mix(T)
    m0, _, s0 = mix(np.full_like(T, T0))
    return 2.5 + cv, 1.5 * (T - T0) + TH * (m - m0), 2.5 * np.log(T / T0) + s - s0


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
    atol = 1e-5 * (ref(grid, 1.0)[0] - 2.5).max()  # peak 1.4653 at 173 K
    para = ref(lo, 1.0)[0]
    np.testing.assert_allclose(fr["cp"][2:], para, rtol=0, atol=atol)
    assert abs(ref(30.0, 0.25)[0][0] - para[-1]) > atol  # normal mode would fail at 30 K


def test_conversion_term_is_nonnegative(tmp_path):
    T = np.arange(20.0, 500.25, 0.5)
    d = _probe(tmp_path, "equilibrium", T)["cp"] - _probe(tmp_path, "frozen", T)["cp"]
    assert (d >= 0).all(), (T[d < 0], d[d < 0])
    # = (theta/T)^2 f (1 - f) (<m>_o - <m>_p)^2, the between-ensemble variance
    (_, ap, _), (_, ao, _) = _rotor(T)
    f = f_eq(T)
    np.testing.assert_allclose(d, (TH / T) ** 2 * f * (1 - f) * (ao - ap) ** 2,
                               rtol=1e-8, atol=1e-12)


def test_frozen_stores_the_fixed_f_mix(tmp_path):
    T = np.array([20.0, 50.0, 100.0, 300.0, 1000.0])
    got = _probe(tmp_path, "frozen", T)
    cp, e, s = ref(T, f_eq(T))
    np.testing.assert_allclose(got["cp"], cp, rtol=1e-10)
    np.testing.assert_allclose(got["e"], e, rtol=1e-10, atol=1e-9)
    np.testing.assert_allclose(got["s"], s, rtol=1e-10, atol=1e-12)
    # cv is the fixed-f derivative of the stored e ...
    h, f = 1e-3, f_eq(T)
    np.testing.assert_allclose((ref(T + h, f)[1] - ref(T - h, f)[1]) / (2 * h), cp - 1, rtol=1e-8)
    # ... and not the derivative along T: at 50 K de/dT - cv = 1.937
    fd = _probe(tmp_path, "frozen", [50.0 * (1 + 1e-6), 50.0 * (1 - 1e-6)])
    dedT = (fd["e"][0] - fd["e"][1]) / (1e-4)
    assert abs(dedT - (got["cp"][1] - 1) - 1.937) < 0.01, dedT
    # so e is not the integral of cv: from 300 K down to 50 K they differ by -80.25 R K
    g = np.linspace(50.0, 300.0, 2501)
    cv = _probe(tmp_path, "frozen", g)["cp"] - 1
    integral = -np.sum(0.5 * (cv[1:] + cv[:-1]) * np.diff(g))
    assert abs(got["e"][1] - integral - (-80.25)) < 0.05, got["e"][1] - integral
    # nor is T ds/dT = cp along T: +25.0 % at 50 K
    tds = 50.0 * (fd["s"][0] - fd["s"][1]) / 1e-4
    assert abs(tds / got["cp"][1] - 1 - 0.250) < 1e-3, tds / got["cp"][1]
