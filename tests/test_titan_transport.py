"""Transport invariants independent of the historical profile comparison."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from kintera.atm2d.source import LocalSourceLinearization
from kintera.kinetics_base.titan.atmosphere import kinetics_base_titan_boundary_pin_mask
from kintera.kinetics_base.titan.coeff1 import build_titan_coeff1
from kintera.kinetics_base.titan.models import KBTitanBoundaryEntry

import kintera as kt


@pytest.fixture(autouse=True)
def double_precision():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


@pytest.mark.parametrize("form", ["mr_exp", "mr_hybrid", "mr_diffusion"])
def test_gravity_switch_and_face_gravity(form):
    n = torch.tensor([[10.0, 5.0, 2.0]])
    state = kt.AtmState2D(
        x1f=[0.0, 1e6, 2e6, 3e6],
        x2f=[0.0, 1.0],
        temperature=torch.full_like(n, 150.0),
        pressure=n,
        concentration=n.unsqueeze(-1) * torch.tensor([0.02, 0.98]),
        gravity=135.0,
        gravity_radius_cm=1e6,
    )
    torch.testing.assert_close(state.gravity_x1f, 135 / torch.arange(1.0, 5.0).square())
    options = {
        "binary_diffusion": torch.eye(2).expand(1, 3, 2, 2) * 1e10,
        "molecular_weights": torch.tensor([2.0, 30.0]),
        "density": n,
    }
    kzz = torch.full_like(n, 1.0e9)
    off = kt.build_transport_matrix(
        state, kzz, form=form, include_gravity=False, **options
    )
    on = kt.build_transport_matrix(state, kzz, form=form, **options)
    assert off.matvec(state.concentration).abs().max() < 1e-15
    assert on.matvec(state.concentration).abs().max() > 1e-8
    state.gravity_radius_cm = None
    flat = kt.build_transport_matrix(state, kzz, form=form, **options)
    assert (
        flat.matvec(state.concentration) - on.matvec(state.concentration)
    ).abs().max() > 1e-8
    system, rhs = kt.build_implicit_step_system(
        state, kzz, 10.0, transport_form=form, include_gravity=False, **options
    )
    torch.testing.assert_close(kt.solve_sparse_system(system, rhs), state.concentration)


RADIUS = 2575e5


def column():
    n = [8e12, 4e12, 1e12]
    atm = SimpleNamespace(
        altitude=[100.0, 115.0, 145.0],
        temperature=[150.0] * 3,
        pressure=[1.0] * 3,
        eddy_diffusion=[0.0] * 3,
        density=n,
        species_profiles={"H2": [0.0] * 3, "N2": n, "M": n},
    )
    return kt.build_kinetics_base_titan_state(
        atm, species=["H2", "N2", "M"], fixed_species=["N2", "M"], coeff1_grid=True
    )


def test_spherical_conservation_and_diffusive_equilibrium():
    ts = column()
    # Deliberately give the third body a large mass. Only N2 sets the bath mass.
    m = torch.tensor([2.0, 28.0, 300.0])
    op = build_titan_coeff1(ts, m, radius_cm=RADIUS)
    test = torch.zeros_like(ts.state.concentration)
    test[0, :, 0] = torch.tensor([2.0, 5.0, 1.0])
    z = ts.state.x1v
    radii = RADIUS + torch.tensor([103.75, 115.0, 137.5]) * 1e5
    volume = radii.square() * ts.state.dx1f
    flux = op.matrix.matvec(test)[0, :, 0] * volume
    assert abs(flux.sum()) < 1e-13 * flux.abs().sum()
    # Pure molecular diffusion, isothermal, n_i ∝ n^(m_i/m_bath).
    test[0, :, 0] = (ts.density[0] / ts.density[0, 0]) ** (2 / 28)
    assert op.matrix.matvec(test).abs().max() < 1e-17
    off = build_titan_coeff1(ts, m, radius_cm=RADIUS, include_gravity=False)
    test[0, :, 0] = ts.density[0] / ts.density[0, 0]
    assert off.matrix.matvec(test).abs().max() < 1e-17
    torch.testing.assert_close(z, torch.tensor([100.0, 115.0, 145.0]) * 1e5)


def test_nonisothermal_face_and_boundary_areas():
    ts = column()
    ts.state.temperature[0, 1] = 170.0
    ts.kzz[0] = torch.tensor([1e6, 3e6, 9e6])
    m = torch.tensor([2.0, 28.0, 0.0])
    op = build_titan_coeff1(
        ts, m, radius_cm=RADIUS, boundaries=[KBTitanBoundaryEntry(3, 0, 2, 6100, "H2")]
    )
    bare = build_titan_coeff1(ts, m, radius_cm=RADIUS)
    d = 7.3e16 * 160**0.75 / 6e12 * (15 / 2.75) ** 0.5
    h_inv = (
        (2e6 + d / 14) * torch.log(torch.tensor(2.0)) + d * (13 / 14) * (20 / 160)
    ) / ((2e6 + d) * 15e5)
    test = torch.zeros_like(ts.state.concentration)
    test[0, :, 0] = torch.tensor([1.0, 0.0, 1.0])
    tendency = bare.matrix.matvec(test)
    expected = (
        -(((2575 + 107.5) / (2575 + 103.75)) ** 2)
        * (d + 2e6)
        * torch.exp(-7.5e5 * h_inv)
        / (7.5e5 * 15e5)
    )
    torch.testing.assert_close(tendency[0, 0, 0], expected, atol=1e-18, rtol=1e-12)
    diff = op.matrix.matvec(test) - tendency
    torch.testing.assert_close(
        diff[0, 0, 0], -h_inv * (d + 2e6) / 7.5e5 * (2575 / 2678.75) ** 2
    )
    assert float(diff[0, -1, 0]) == pytest.approx(-6100 / 15e5 * (2720 / 2712.5) ** 2)
    influx = build_titan_coeff1(
        ts, m, radius_cm=RADIUS, boundaries=[KBTitanBoundaryEntry(4, 0, 4, -1e9, "H2")]
    )
    assert float(influx.flux[0, -1, 0]) == pytest.approx(
        1e9 / 15e5 * (2575 / 2712.5) ** 2
    )


def test_coupled_correction_satisfies_weighted_end_rows():
    ts = column()
    c0 = ts.state.concentration.clone()
    c0[0, :, 0] = torch.tensor([2.0, 5.0, 7.0])
    current = c0.clone()
    current[0, :, 0] += 0.5
    op = build_titan_coeff1(
        ts,
        torch.tensor([2.0, 28.0, 0.0]),
        radius_cm=RADIUS,
        boundaries=[KBTitanBoundaryEntry(4, 0, 4, -1e6, "H2")],
    )
    loss = -0.1 * torch.eye(3).expand(1, 3, 3, 3)
    chem = LocalSourceLinearization(tendency=-0.1 * current, jacobian=loss)
    pins, _ = kinetics_base_titan_boundary_pin_mask(ts)
    new = current + op.correction(100.0, c0, current, chem, ts.density, pins)
    torch.testing.assert_close(new[pins], c0[pins])
    local = ((new - c0) / 100.0 + 0.1 * new)[0, :, 0]
    w = torch.tensor([[0.75, 0.25, 0], [0, 1.0, 0], [0, 0.25, 0.75]])
    torch.testing.assert_close(w @ local, (op.matrix.matvec(new) + op.flux)[0, :, 0])


def test_methane_pin_is_optional(tmp_path):
    path = tmp_path / "boundary.inp"
    path.write_text("5 0.014 2 1000 CH4\n")
    n = [1e12] * 25
    atm = SimpleNamespace(
        altitude=list(map(float, range(25))),
        density=n,
        temperature=[150.0] * 25,
        pressure=n,
        eddy_diffusion=n,
        species_profiles={"CH4": [0.025] * 25},
        mixing_ratio_species_profiles=["CH4"],
    )
    for cheng in (True, False):
        ts = kt.build_kinetics_base_titan_state(
            atm, boundary_path=path, cheng_cold_trap=cheng
        )
        pins, values = kinetics_base_titan_boundary_pin_mask(ts)
        assert int(pins.sum()) == (25 if cheng else 1)
        assert values[0, 0, 0].item() == pytest.approx(
            (0.025 if cheng else 0.014) * 1e12
        )


def test_moses00_against_fortran_coefficients(monkeypatch):
    """Compare L80 with UM-TITAN COEFF1.f90 at the supplied KB restart."""
    from kintera.kinetics_base.titan.config import get_titan_config, set_titan_config

    case = Path(__file__).resolve().parents[1] / "examples" / "titan_moses00"
    monkeypatch.syspath_prepend(str(case))
    import run_transport as model

    previous = get_titan_config()
    try:
        set_titan_config(
            model.TitanConfig(photo_allow_radicals=True, disable_chemb_overrides=True)
        )
        ts, _, sources, boundaries = model.active_case(pin_ch4=False)
    finally:
        set_titan_config(previous)
    assert len(sources) == 1  # chemistry alone, no duplicate flux sources
    assert ts.state.nlyr == 82
    pins, _ = kinetics_base_titan_boundary_pin_mask(ts)
    assert int(pins[0, :, ts.species.index("CH4")].sum()) == 1
    op = build_titan_coeff1(
        ts,
        model.moses_masses(ts.species),
        radius_cm=model.RADIUS_CM,
        boundaries=boundaries,
    )
    # Fortran uses single precision inputs and the opposite tendency sign.
    # Rows contain -B, -C, -A (self, upper neighbour, lower neighbour).
    reference = {
        "CH4": [-0.00305865554, 0.00199727243, 0.00115753678],
        "C3H8": [-0.00237149703, 0.00182684257, 0.000750373315],
        "C4H2": [-0.00232713095, 0.00184957198, 0.000706227555],
        "HC3N": [-0.00232120598, 0.00185414967, 0.000699514323],
    }
    for name, expected in reference.items():
        field = torch.zeros_like(ts.state.concentration)
        i = ts.species.index(name)
        level = 80 - model.FIRST
        for offset, coefficient in zip((0, 1, -1), expected):
            field.zero_()
            field[0, level + offset, i] = 1
            value = op.matrix.matvec(field)[0, level, i].item()
            assert value == pytest.approx(coefficient, rel=1e-6)
