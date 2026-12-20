"""Reproduce the Titan moses00 reaction-rate and profile comparisons."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from kintera.kinetics_base.titan.config import TitanConfig, set_titan_config
from kintera.kinetics_base.titan.transport_diffusion import (
    kinetics_base_titan_cheng_diffusion,
    kinetics_base_titan_species_masses,
)

import kintera as kt

HERE = Path(__file__).resolve().parent
MODEL = HERE / "data/model"
PUN = MODEL / "kindata/kindata.titan.moses00.pun"
BOUNDARY = MODEL / "boundary/boundary.moses00.inp"
PHOTO = HERE / "data/photolysis"
CATALOG = PHOTO / "Cheng_catalog_v4.dat"
CROSS = PHOTO / "Cheng_cross"


def build_case():
    # The loader silently skips missing cross sections. Check the whole catalog
    # before using it, including filenames with suffixes after ".DAT".
    files = {
        line[60:].strip() for line in CATALOG.read_text().splitlines() if line.strip()
    }
    if len(files) != 499:
        raise ValueError(
            f"Expected 499 cross sections, found {len(files)} in {CATALOG}"
        )
    for name in sorted(files):
        if not (CROSS / name).stat().st_size:
            raise ValueError(f"Empty cross section: {name}")

    pun = kt.parse_kinetics_base_pun(str(PUN))
    if (len(pun.species), len(pun.reactions)) != (87, 521):
        raise ValueError("Expected the 87-species, 521-reaction moses00 network")
    # Keep the IVARYF and IFIX order in kinetics.inp. M is the third body.
    names = {s.id: s.name for s in pun.species}
    varying = [names[i] for i in [1, *range(3, 46), *range(68, 84)]]
    fixed = [names[i] for i in [67, 2, *range(46, 67), *range(84, 88)]]
    atm = kt.parse_kinetics_base_atmosphere(str(MODEL / "atm/atm.titan.moses00.kt.inp"))
    profiles = atm.species_profiles
    zeros = [0.0] * len(atm.altitude)
    for name in fixed:
        profiles.setdefault(name, zeros)
    profiles["M"] = atm.density
    # The neutral model has no aerosol chemistry. Loading the JDUST profile
    # as a photochemical absorber would extinguish the incident flux.
    profiles["JDUST"] = zeros
    atm.species_profiles = profiles
    ts = kt.build_kinetics_base_titan_state(
        atm,
        species=varying + fixed,
        fixed_species=fixed,
        boundary_path=BOUNDARY,
        pun_path=PUN,
    )
    terms = kt.build_kinetics_base_titan_source_terms(
        PUN,
        boundary_path=BOUNDARY,
        run_input_path=MODEL / "case/kinetics.inp",
        photo_catalog_path=CATALOG,
        cross_dir=CROSS,
        flux_path=MODEL / "flux2atmos.inp",
    )
    species = set(ts.species)
    terms = [
        t for t in terms if species.issuperset((t.reactants or []) + (t.products or []))
    ]
    for term in terms:
        term.parameters["freeze_actinic_flux"] = False
    return ts, terms, pun, profiles


def load_profiles(ts, profiles):
    """Load mixing ratios as number densities and set the boundary pin values."""
    c = ts.concentration.clone()
    for i, name in enumerate(ts.species):
        if name not in ("M", "JDUST"):
            c[0, :, i] = torch.tensor(profiles[name]) * ts.density[0]
    ts.concentration = ts.state.concentration = c
    return c[0].numpy().copy()


def compare(output, name, levels, actual, *, atol):
    """Match rows by name, keeping the historical tables read-only."""
    header = ["species" if name == "ratios" else "reaction", *[f"L{i}" for i in levels]]
    with (HERE / f"{name}.tsv").open() as stream:
        rows = csv.reader(stream, delimiter="\t")
        if next(rows) != header:
            raise ValueError(f"Unexpected {name} reference columns")
        expected = {key: [float(x) for x in values] for key, *values in rows}
    if expected.keys() != actual.keys():
        raise ValueError(f"Unexpected {name} rows: {expected.keys() ^ actual.keys()}")
    measured = np.array([actual[key] for key in expected])
    reference = np.array(list(expected.values()))
    with (output / f"{name}.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        for key in expected:
            writer.writerow([key, *actual[key]])
    np.testing.assert_allclose(
        measured,
        reference,
        rtol=1e-6,
        atol=atol,
        equal_nan=False,
        err_msg=f"Historical moses00 {name} changed",
    )
    print(
        f"{name}: {measured.size} checks passed, max absolute difference "
        f"{np.max(np.abs(measured - reference)):.3g}"
    )


def check_rates(ts, terms, output):
    """Reproduce the historical first-reactant loss diagnostic at fort.50."""
    levels = [20, 40, 60, 80]
    rates = {}
    for term in terms:
        if term.kind not in ("pun_photo_rate_reaction", "pun_thermal_reaction"):
            continue
        (source,) = kt.build_kinetics_base_titan_atm2d_source_terms(ts, [term])
        tendency = source.linearize(ts.state).tendency
        first = ts.species.index(term.reactants[0])
        coef = (term.parameters.get("reactant_coefficients") or [1])[0]
        reaction = "+".join(term.reactants) + "->" + "+".join(term.products)
        key = f"{term.reaction_id}:pun_:{reaction}"
        rates[key] = -tendency[0, levels, first].numpy() / max(coef, 1)
    compare(output, "rates", levels, rates, atol=1e-30)


def integrate(ts, terms, pun):
    """Advance the relaxed reference column with the original 60-step schedule."""
    sources = kt.build_kinetics_base_titan_core_source_terms(ts, str(PUN), terms)
    masses = kinetics_base_titan_species_masses(
        ts.species, {s.name: s for s in pun.species}
    )
    diffusion = kinetics_base_titan_cheng_diffusion(
        ts.state, masses, density=ts.density
    )
    for step, dt in enumerate(np.geomspace(1e-3, 1e7, 60), start=1):
        matrix, rhs = kt.build_implicit_step_system(
            ts.state,
            ts.kzz,
            float(dt),
            density=ts.density,
            transport_form="mr_hybrid",
            source_terms=sources,
            binary_diffusion=diffusion,
            molecular_weights=masses,
        )
        matrix, rhs = kt.apply_kinetics_base_titan_dirichlet_rows(matrix, rhs, ts)
        c = kt.solve_sparse_system(matrix, rhs)
        if not torch.isfinite(c).all():
            raise FloatingPointError(f"Non-finite concentration at step {step}")
        ts.state.concentration = kt.apply_kinetics_base_titan_boundary_pins(
            c.clamp_min(0), ts
        )
        if step % 10 == 0:
            print(f"Step {step}/60, dt = {dt:.3g} s", flush=True)
    return ts.state.concentration[0].numpy()


def run(output, rates_only=False):
    output.mkdir(parents=True, exist_ok=True)
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    # The KB-2012 case used radical photolysis, excluded the XSCN block and
    # was compiled without the Titan-specific UPDATE_CHEMB overrides.
    set_titan_config(
        TitanConfig(photo_allow_radicals=True, disable_chemb_overrides=True)
    )
    ts, terms, pun, profiles = build_case()
    print(
        f"{len(ts.species)} species, {len(pun.reactions)} reactions, {ts.state.nlyr} levels"
    )
    load_profiles(ts, profiles)
    check_rates(ts, terms, output)
    if rates_only:
        return

    # The integration starts from the converged KB profile, whereas the
    # individual rate snapshot above uses the input atmosphere.
    ref = kt.parse_kinetics_base_atmosphere(str(MODEL / "case/fort.7.kt"))
    initial = load_profiles(ts, ref.species_profiles)
    final = integrate(ts, terms, pun)
    np.savez_compressed(
        output / "profiles.npz",
        species=np.array(ts.species),
        altitude_km=ts.state.x1v.numpy() / 1e5,
        density=ts.density[0].numpy(),
        temperature=ts.state.temperature[0].numpy(),
        c_kb=initial,
        c_kintera=final,
    )
    levels = [40, 60, 70, 80]
    ratios = {}
    for name in (
        "CH3",
        "C2H2",
        "C2H6",
        "HCN",
        "HC3N",
        "C6H6",
        "C4H2",
        "C3H3",
        "CH3C2H",
    ):
        i = ts.species.index(name)
        ratios[name] = final[levels, i] / initial[levels, i]
    compare(output, "ratios", levels, ratios, atol=1e-9)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE / "output")
    parser.add_argument(
        "--rates-only", action="store_true", help="Skip the 60-step integration"
    )
    parser.add_argument(
        "--no-plot", action="store_true", help="Skip the Cassini/Huygens figure"
    )
    args = parser.parse_args()
    run(args.output_dir, args.rates_only)
    if not args.rates_only and not args.no_plot:
        from plot_profiles import plot

        plot(args.output_dir)
