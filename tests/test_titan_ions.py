"""Checks on the public moses00 positive-ion subset and coupled implicit step."""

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
    from run_transport import PUN

    ts, ion = column
    assert len(ion.names) == 46 and len(ion.xs) == 24
    assert ion.k.shape[-1] == 715
    assert (ion.k > 0).all() and ion.k.max() < 1e-5
    recombination = ion.stoich[ion.stoich[:, -1] == -1]
    assert len(recombination) == 129
    assert (recombination[:, ion.n : -1] < 0).any(dim=0).all()
    # Independent atom counts from the neutral input and charged formulae.
    atoms = {}
    for line in PUN.read_text().splitlines()[3:]:
        row = line.split()
        if len(row) == 9 and row[0].endswith(".") and row[1] in ts.species:
            atoms[row[1]] = [*map(int, row[4:]), 0]
    for name in ion.names:
        counts = [0, 0, 0, 0, 0, 1]
        for element, count in re.findall(r"([HCON])(\d*)", name):
            counts[["H", "He", "C", "O", "N"].index(element)] += int(count or 1)
        atoms[name] = counts
    atoms["E"] = [0, 0, 0, 0, 0, -1]
    composition = torch.tensor(
        [atoms[s] for s in [*ts.species, *ion.names, "E"]], dtype=torch.float64
    )
    assert (ion.stoich @ composition == 0).all()
    assert (ion.stoich[:, ts.species.index("PROD")] == 0).all()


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


def test_derivatives_and_schur_complement(column, monkeypatch):
    ts, ion = column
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
        full.tendency[..., n:].sum(-1), ion.pairs - ion.recombination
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
