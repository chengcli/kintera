"""Checks on the public moses00 charged chemistry and coupled implicit step."""

import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from kintera.atm2d.source import LocalSourceLinearization
from kintera.kinetics_base.titan.config import (
    TitanConfig,
    get_titan_config,
    set_titan_config,
)

CASE = Path(__file__).resolve().parents[1] / "examples" / "titan_moses00"


@pytest.fixture(scope="module")
def column():
    config = get_titan_config()
    dtype = torch.get_default_dtype()
    threads = torch.get_num_threads()
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.syspath_prepend(str(CASE))
            from ions import IonColumn
            from run_transport import active_case

            torch.set_default_dtype(torch.float64)
            torch.set_num_threads(1)
            set_titan_config(
                TitanConfig(photo_allow_radicals=True, disable_chemb_overrides=True)
            )
            ts, _, sources, _ = active_case(False)
            yield ts, IonColumn(ts, sources[0])
    finally:
        set_titan_config(config)
        torch.set_default_dtype(dtype)
        torch.set_num_threads(threads)


def test_atom_and_charge_balance(column):
    ts, ion = column
    assert len(ion.names) == 46 and len(ion.xs) == 24
    assert ion.k.shape[-1] == 715
    assert (ion.k > 0).all() and ion.k.max() < 1e-5
    recombination = ion.stoich[ion.stoich[:, -1] == -1]
    assert len(recombination) == 129
    assert (recombination[:, ion.n : -1] < 0).any(dim=0).all()
    assert (ion.stoich @ composition(ts, ion) == 0).all()
    assert (ion.stoich[:, ts.species.index("PROD")] == 0).all()


def composition(ts, ion):
    from run_transport import PUN

    # Independent atom counts from the neutral input and charged formulae.
    atoms = {}
    for line in PUN.read_text().splitlines()[3:]:
        row = line.split()
        if len(row) == 9 and row[0].endswith(".") and row[1] in ts.species:
            atoms[row[1]] = [*map(int, row[4:]), 0]
    for name in ion.names:
        counts = [0, 0, 0, 0, 0, 1 if name.endswith("+") else -1]
        for element, count in re.findall(r"([HCON])(\d*)", name):
            counts[["H", "He", "C", "O", "N"].index(element)] += int(count or 1)
        atoms[name] = counts
    atoms["E"] = [0, 0, 0, 0, 0, -1]
    return torch.tensor(
        [atoms[s] for s in [*ts.species, *ion.names, "E"]], dtype=torch.float64
    )


def test_primary_budget_and_response(column, monkeypatch):
    from run_transport import scale_spectrum

    ts, ion = column
    meta = ion.core._photo_meta
    opacity = meta[0].parameters["total_cross_section_by_species"]
    assert (ion.xs >= 0).all()
    parents = ion.first[: len(ion.xs)]
    for idx in parents.unique():
        name = ts.species[idx]
        available = np.array(opacity[name])
        for t in meta:
            if t.reactants == [name] and name not in t.products:
                available -= t.parameters["cross_section"]
        xs = ion.xs[parents == idx].sum(0).numpy()
        assert np.all(xs <= available.clip(min=0) + 1e-30)
    for t in meta:
        monkeypatch.setitem(t.parameters, "flux", t.parameters["flux"])
    ion.linearize(ts.state)
    base = ion.pairs.sum()
    assert base > 0
    scale_spectrum(ion.core, "all")
    ion.linearize(ts.state)
    assert 5.8 < ion.pairs.sum() / base <= 6.0
    for t in meta:
        t.parameters["flux"] = [0.0] * len(t.parameters["flux"])
    assert not ion.linearize(ts.state).tendency.any()


@pytest.mark.parametrize("mode", [None, "full"])
def test_derivatives_and_schur_complement(column, monkeypatch, mode):
    from ions import IonColumn

    ts, ion = column
    if mode:
        ion = IonColumn(ts, ion.core, haze=mode, sticking=0.5)
    # One layer, nonzero reactants and a frozen photon field.
    n = ion.n
    m = len(ion.names)
    state = SimpleNamespace(concentration=torch.full((1, 1, n), 1e6))
    monkeypatch.setattr(ion, "density", torch.full((1, 1, m), 10.0))
    monkeypatch.setattr(ion, "k", ion.k[:, -1:])
    flux = ion.core.actinic_flux(ts.state)[:, -1:]
    monkeypatch.setattr(ion.core, "actinic_flux", lambda state: flux)
    full = ion.linearize(state)
    torch.testing.assert_close(
        full.tendency[..., n : n + ion.npos].sum(-1), ion.pairs - ion.recombination
    )
    start = ion.density * 0.99
    chem = LocalSourceLinearization(
        tendency=torch.ones((1, 1, n)), jacobian=-torch.eye(n)[None, None] * 0.01
    )
    dt = 0.1
    reduced, response = ion.eliminate(state, chem, dt, start)
    dc = torch.linalg.solve(
        torch.eye(n) / dt - reduced.jacobian, reduced.tendency.unsqueeze(-1)
    ).squeeze(-1)
    rhs = full.tendency.clone()
    rhs[..., :n] += chem.tendency
    rhs[..., n:] += (start - ion.density) / dt
    matrix = torch.eye(n + m) / dt - full.jacobian
    matrix[..., :n, :n] -= chem.jacobian
    expected = torch.linalg.solve(matrix, rhs.unsqueeze(-1)).squeeze(-1)
    c, i = state.concentration, ion.density
    ion.update(response, dc)
    torch.testing.assert_close(
        torch.cat((dc, ion.density - i), -1), expected, atol=1e-12, rtol=1e-11
    )

    direction = torch.linspace(-1, 1, n + m)
    direction[:n] *= 1e5

    def evaluate(delta):
        state.concentration = c + delta * direction[:n]
        ion.density = i + delta * direction[n:]
        return ion.linearize(state).tendency

    fd = (evaluate(0.01) - evaluate(-0.01)) / 0.02
    torch.testing.assert_close(full.jacobian @ direction, fd, atol=1e-12, rtol=1e-9)


@pytest.mark.parametrize("sticking", [0.0, 0.4, 1.0])
def test_anion_and_particle_conservation(column, sticking):
    from haze import AMU
    from ions import IonColumn

    ts, pos = column
    ion = IonColumn(ts, pos.core, haze="full", sticking=sticking)
    counts = composition(ts, ion)
    # Close the CHN and charge ledger including the terminal reservoirs.
    balance = ion.stoich @ counts
    for i, (family, solid) in ion.haze.sinks.items():
        c, h, n = solid
        balance[i + len(ion.xs)] += balance.new_tensor([h, 0, c, 0, n, 0])
        if family == "ion_pair":
            assert c >= 8
        if family == "aromatic":
            assert (c, h, n) == (8, 6, 0)
        assert np.isclose(
            ion.haze.weights[i].sum().item() / AMU, 12.011 * c + 1.008 * h + 14.007 * n
        )
    assert not balance.any()
    assert not (ion.haze.impact.impact_stoich @ counts).any()
    assert not (ion.haze.impact.dea_stoich @ counts).any()
    assert ion.haze.poly.count_nonzero() == 6
    assert not ion.stoich[:, ts.species.index("PROD")].any()
    # All 46 x 5 mutual-neutralization rates must sum to k per pair,
    # independent of dissociative branching and particle capture.
    pair = (ion.loss > 0) & (ion.stoich[:, -1] == 0)
    a = ion.first[pair] - ion.n
    b = ion.second[pair[len(ion.xs) :]] - ion.n - ion.npos
    rates = ion.k[..., pair[len(ion.xs) :]]
    total = rates.new_zeros((*rates.shape[:-1], 46 * 5))
    total.index_add_(-1, 5 * a + b, rates)
    torch.testing.assert_close(total, torch.full_like(total, 1e-7), rtol=1e-13, atol=0)
    ion.density.fill_(1)
    assert torch.all(ion.electrons == 41)
    ion.linearize(ts.state)
    assert (ion.haze.sources(ts.state)[..., -1].max() > 0).item() == bool(sticking)


def test_impact_energy_and_attachment(column):
    from haze import Photoelectrons

    names = ["N2", "N2+", "HCN", "CN-", "H", "E"]
    wave = np.array([0.0, 200.0, 600.0, 790.0])
    photo = [("N2", ["N2+", "E"], np.array([0.0, 1.0, 1.0, 1.0]))]
    y = torch.ones((1, 1, len(names)))
    pe = Photoelectrons(wave, photo, names, y)

    def apply(mode, j):
        flux = torch.zeros(1, 1, len(wave))
        flux[..., j] = 1
        t = torch.zeros_like(y[..., :-1])
        return pe.apply(mode, flux, y, t, torch.zeros(1, 1, len(names) - 1, len(names)))

    assert apply("primary", 1)[0] == 0
    assert apply("impact", 1)[1] == 0
    assert apply("full", 2)[0] == 0
    assert apply("full", 3)[1] == 0
    impact, dea = apply("full", 1)
    assert impact.item() == pytest.approx(
        (12398.42 / 200 - 12398.42 / 790 - 15.58) / 34.1
    )
    assert 0 < dea < 1 + impact


def test_haze_mass_and_time_average(column):
    from haze import FAMILIES
    from summarize_haze import measure_haze
    from summarize_uv import column_weights

    # Two time steps with different durations and one nonzero family per step.
    z = np.array([300.0, 600.0, 900.0])
    zero = np.zeros_like(z)
    source = np.zeros((2, 3, 4))
    source[0, 0, 1] = 2e-20
    source[1, 2, 0] = 4e-20
    data = {
        "altitude_km": z,
        "steps": np.array([1.0, 3.0]),
        "haze_sources": source,
        "haze_families": FAMILIES,
        "ion_production": zero,
        "c_ions": zero[:, None],
        "ion_charge": np.ones(1),
        "electron_density": zero,
        "primary_pairs": zero,
        "secondary_pairs": zero,
        "changes": zero,
        "prod_source": zero,
        "mutual_neutralization": zero,
        "dissociative_attachment": zero,
    }
    row = measure_haze(data, np.array([0.25, 1.0, 1.0, 1.0]))
    w = column_weights(z)
    np.testing.assert_allclose(row["mass_g_cm-2"], (2 * w[0] + 3 * w[2]) * 1e-20)
    np.testing.assert_allclose(row["average_g_cm-2_s-1"], row["mass_g_cm-2"] / 4)
    np.testing.assert_allclose(row["above_800km_g_cm-2_s-1"], w[2] * 1e-20)
    assert row["fraction_below_500km"] == 0
    assert row["anion_peak_cm-3"] == 0
    gas = np.ones_like(source[..., 0]) * 2e-21
    data["dinitrile_source"] = gas
    assert (
        measure_haze(data, np.array([0.25, 1.0, 1.0, 1.0]))["mass_g_cm-2"]
        == row["mass_g_cm-2"]
    )
    retained = measure_haze(data, np.array([0.25, 1.0, 1.0, 1.0]), 0.5)
    np.testing.assert_allclose(
        retained["mass_g_cm-2"] - row["mass_g_cm-2"], w.sum() * 4e-21
    )


def test_dinitrile_product_branch(column):
    from haze import dinitrile_rate
    from ions import IonColumn

    ts, pos = column
    # Check the published piecewise fit. The underlying RRKM point at
    # 175 K is 4.17e-11, about 4% higher than the sum of the fitted channels.
    k = dinitrile_rate(torch.tensor([94.0, 150.0, 151.0, 175.0, 300.0]))
    expected = (
        torch.tensor([3.63286214, 3.99880530, 3.86750011, 4.00717569, 4.5708]) * 1e-11
    )
    torch.testing.assert_close(k, expected, rtol=2e-9, atol=0)
    with pytest.raises(ValueError):
        dinitrile_rate(torch.tensor([301.0]))
    ion = IonColumn(ts, pos.core, haze="dinitrile")
    assert ion.charge.tolist().count(-1.0) == 5
    atom_counts = composition(ts, ion)
    j = ion.haze.volatile.nonzero().item()
    assert ion.haze.weights[j].sum() == 0
    reaction = ion.stoich[len(ion.xs) + j]
    assert reaction[ts.species.index("H")] == 1
    assert (reaction @ atom_counts).tolist() == [-2.0, 0.0, -4.0, 0.0, -2.0, 0.0]
    ion.linearize(ts.state)
    assert ion.haze.gas_source.min() >= 0 and ion.haze.gas_source.max() > 0
    assert ion.secondary.max() > 0
