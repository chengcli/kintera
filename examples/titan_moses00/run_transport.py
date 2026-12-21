"""Run Titan COEFF1 transport with optional ion chemistry and UV perturbations."""

import argparse
import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from haze import MODES, WITH_ANIONS
from kintera.kinetics_base.titan.atmosphere import kinetics_base_titan_boundary_pin_mask
from kintera.kinetics_base.titan.coeff1 import build_titan_coeff1
from kintera.kinetics_base.titan.parsing import parse_kinetics_base_boundary
from run_moses00 import (
    BOUNDARY,
    HERE,
    MODEL,
    PUN,
    TitanConfig,
    build_case,
    integrate,
    load_profiles,
    set_titan_config,
)

import kintera as kt

RADIUS_CM = 2575e5
SPECIES = ("CH4", "C2H2", "C2H4", "C2H6", "C3H8", "C4H2", "HCN", "HC3N")
FIRST = 9  # NALT1=10 (one-based), NALT2=91


def moses_masses(species):
    """Read the five atom counts in this PUN, whose first count is H.

    The 2.7.4 PUN reader treats that column as a molecular weight.
    """
    lines = PUN.read_text().splitlines()
    weights = np.array(lines[2].split()[1::2], dtype=float)
    masses = {}
    for line in lines[3:]:
        row = line.split()
        if len(row) == 9 and row[0].endswith("."):
            masses[row[1]] = weights @ np.array(row[4:], dtype=int)
            if len(masses) == 87:
                break
    return torch.tensor([masses[s] for s in species])


def active_case(pin_ch4):
    full, terms, _, profiles = build_case()
    atm = kt.parse_kinetics_base_atmosphere(str(MODEL / "atm/atm.titan.moses00.kt.inp"))
    ref = kt.parse_kinetics_base_atmosphere(str(MODEL / "case/fort.7.kt"))
    np.testing.assert_array_equal(np.flatnonzero(ref.density), np.arange(FIRST, 91))
    for field in ("density", "altitude"):
        np.testing.assert_array_equal(
            getattr(atm, field)[FIRST:], getattr(ref, field)[FIRST:]
        )
    active = SimpleNamespace(
        **{
            k: getattr(atm, k)[FIRST:]
            for k in (
                "altitude",
                "density",
                "pressure",
                "temperature",
                "eddy_diffusion",
            )
        },
        species_profiles={s: v[FIRST:] for s, v in profiles.items()},
        mixing_ratio_species_profiles=atm.mixing_ratio_species_profiles,
    )
    ts = kt.build_kinetics_base_titan_state(
        active,
        species=full.species,
        fixed_species=full.fixed_species,
        boundary_path=BOUNDARY,
        pun_path=PUN,
        cheng_cold_trap=pin_ch4,
        coeff1_grid=True,
    )
    initial = load_profiles(ts, {s: v[FIRST:] for s, v in ref.species_profiles.items()})
    boundaries = parse_kinetics_base_boundary(BOUNDARY)
    # The KB restart already satisfies the prescribed CH4 mixing ratio.
    ch4 = next(b for b in boundaries if b.species == "CH4")
    np.testing.assert_allclose(
        initial[0, ts.species.index("CH4")], ch4.lower_value * active.density[0]
    )
    # COEFF1 applies velocity and flux boundaries itself.
    local = [t for t in terms if "_boundary_" not in t.kind]
    sources = kt.build_kinetics_base_titan_core_source_terms(ts, str(PUN), local)
    return ts, initial, sources, boundaries


def radial_control(output):
    """Change only face gravity in the historical 91-level calculation."""
    ts, terms, pun, _ = build_case()
    ref = kt.parse_kinetics_base_atmosphere(str(MODEL / "case/fort.7.kt"))
    initial = load_profiles(ts, ref.species_profiles)
    ts.state.gravity_radius_cm = RADIUS_CM
    final = integrate(ts, terms, pun)
    np.savez_compressed(
        output / "profiles.npz",
        species=np.array(ts.species),
        levels=np.arange(91),
        altitude_km=ts.state.x1v.numpy() / 1e5,
        density=ts.density[0].numpy(),
        temperature=ts.state.temperature[0].numpy(),
        c_kb=initial,
        c_kintera=final,
    )
    report(output, ts.species, initial, final, np.arange(91))


SPECTRA = ("base", "euv", "lya", "fuv", "all")


def scale_spectrum(core, spectrum):
    """Apply the band perturbations to the incident flux, in Angstroms."""
    if spectrum not in SPECTRA:
        raise ValueError(f"Unknown spectrum {spectrum}")
    params = core._photo_meta[0].parameters
    wave = np.asarray(params["wavelengths"])
    flux = np.array(params["flux"])
    if spectrum in ("euv", "all"):
        flux[wave < 1000] *= 6
    if spectrum in ("lya", "all"):
        flux[(wave >= 1200) & (wave <= 1230)] *= 2.9
    if spectrum in ("fuv", "all"):
        flux[(wave >= 1500) & (wave <= 2100)] *= 1.25
    for t in core._photo_meta:
        t.parameters["flux"] = flux.tolist()


def run(
    output,
    *,
    pin_ch4=False,
    substeps=1,
    single=False,
    extra_steps=0,
    radial=False,
    ions=False,
    spectrum="base",
    haze=None,
    ion_sticking=1.0,
):
    if haze:
        ions = True
    if haze not in WITH_ANIONS and ion_sticking != 1:
        raise ValueError("Ion sticking requires anions")
    if substeps < 1 or extra_steps < 0:
        raise ValueError("Require substeps >= 1 and extra_steps >= 0")
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    set_titan_config(
        TitanConfig(photo_allow_radicals=True, disable_chemb_overrides=True)
    )
    output.mkdir(parents=True, exist_ok=True)
    if radial:
        if (
            pin_ch4
            or substeps != 1
            or single
            or extra_steps
            or ions
            or spectrum != "base"
        ):
            raise ValueError("The radial control always uses the historical settings")
        return radial_control(output)
    ts, initial, sources, boundaries = active_case(pin_ch4)
    state = ts.state
    scale_spectrum(sources[0], spectrum)
    ion = None
    if ions:
        from ions import IonColumn

        if single:
            raise ValueError("Ion chemistry requires a converged nonlinear solve")
        ion = IonColumn(ts, sources[0], haze=haze, sticking=ion_sticking)
        print(
            f"{len(ion.names)} ions, {len(ion.xs)} photo and {ion.k.shape[-1]} binary channels",
            flush=True,
        )
    masses = moses_masses(ts.species)
    mask, _ = kinetics_base_titan_boundary_pin_mask(ts)
    levels = np.arange(FIRST, 91)
    schedule = np.r_[np.geomspace(1e-3, 1e7, 60), np.full(extra_steps, 1e7)]
    steps = np.repeat(schedule / substeps, substeps)
    print(
        f"Active L{FIRST}–90, CH4 pins {int(mask[0, :, ts.species.index('CH4')].sum())}, "
        f"{len(steps)} steps, {steps.sum():.6g} s"
    )
    iterations = []
    changes = []
    min_fraction = 0.0
    if haze:
        history = []
        gas_history = []
    for step, dt in enumerate(steps, start=1):
        c0 = state.concentration
        if ion is not None:
            ion_start = ion.density
        for iteration in range(1, 17):
            op = build_titan_coeff1(
                ts, masses, radius_cm=RADIUS_CM, boundaries=boundaries
            )
            chem = kt.build_source_linearization(state, sources)
            if ion is not None:
                chem, response = ion.eliminate(state, chem, float(dt), ion_start)
            current = state.concentration
            correction = op.correction(float(dt), c0, current, chem, ts.density, mask)
            trial = current + correction
            if not torch.isfinite(trial).all():
                raise FloatingPointError(f"Non-finite concentration at step {step}")
            new = trial.clamp_min(0)
            scale = torch.maximum(new, current) + ts.density.unsqueeze(-1) * 1e-18
            change = float(((new - current).abs() / scale).max())
            if ion is not None:
                ion_change, ion_min = ion.update(response, new - current)
                change = max(change, ion_change)
            state.concentration = new
            if single or change < 1e-6:
                break
        else:
            raise RuntimeError(
                f"Step {step} failed to converge, scaled update {change:g}"
            )
        if ion is not None and ion_min < -1e-12:
            raise FloatingPointError(f"Negative ion density {ion_min:g} at step {step}")
        if haze:
            if ion.electrons.min() < -1e-12:
                raise FloatingPointError(f"Negative electron density at step {step}")
            ion.linearize(state)
            history.append(ion.haze.sources(state)[0].numpy())
            if haze == "dinitrile":
                gas_history.append(ion.haze.gas_source[0].numpy())
        minimum = float((trial / ts.density.unsqueeze(-1)).min())
        if minimum < -1e-18:
            raise FloatingPointError(
                f"Negative mixing ratio {minimum:g} at step {step}"
            )
        min_fraction = min(min_fraction, minimum)
        iterations.append(iteration)
        changes.append(change)
        if step % 10 == 0:
            print(
                f"Step {step}/{len(steps)}, dt = {dt:.3g} s, "
                f"{iteration} solves, scaled update {change:.2g}",
                flush=True,
            )

    op = build_titan_coeff1(ts, masses, radius_cm=RADIUS_CM, boundaries=boundaries)
    chem = kt.build_source_linearization(state, sources)
    tendency = chem.tendency
    diagnostics = {}
    if ion is not None:
        coupled = ion.linearize(state)
        tendency = tendency + coupled.tendency[..., : ion.n]
        diagnostics = ion.profiles()
        diagnostics["ion_benzene_net"] = coupled.tendency[
            0, :, ts.species.index("C6H6")
        ].numpy()
        delta = (ion.density - ion_start) / dt
        storage = delta[..., : ion.npos].sum(-1)
        if haze:
            diagnostics["haze_sources"] = np.stack(history)
            if gas_history:
                diagnostics["dinitrile_source"] = np.stack(gas_history)
            diagnostics["electron_budget_error"] = (
                (delta - coupled.tendency[..., ion.n :]) @ ion.charge
            )[0].numpy()

        diagnostics["charge_budget_error"] = (storage - ion.pairs + ion.recombination)[
            0
        ].numpy()
    residual = op.residual(state.concentration, tendency).masked_fill(mask, torch.nan)
    final = state.concentration[0].numpy()
    z = state.x1v.numpy() / 1e5
    np.savez_compressed(
        output / "profiles.npz",
        species=np.array(ts.species),
        levels=levels,
        altitude_km=z,
        density=ts.density[0].numpy(),
        temperature=state.temperature[0].numpy(),
        c_kb=initial,
        c_kintera=final,
        residual=residual[0].numpy(),
        steps=steps,
        pins=mask[0].numpy(),
        iterations=iterations,
        changes=changes,
        min_fraction=min_fraction,
        spectrum=spectrum,
        prod_source=tendency[0, :, ts.species.index("PROD")].numpy(),
        **diagnostics,
    )
    print(
        f"Most negative mixing ratio before clipping at accepted steps: {min_fraction:.3g}"
    )
    report(output, ts.species, initial, final, levels)


def report(output, species, initial, final, levels):
    indices = [species.index(s) for s in SPECIES]
    with (output / "ratios.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["species", "L40", "L60", "L70", "L80", "L90"])
        for i, name in enumerate(species):
            rows = np.array([40, 60, 70, 80, 90]) - levels[0]
            with np.errstate(divide="ignore", invalid="ignore"):
                ratios = final[rows, i] / initial[rows, i]
            writer.writerow([name, *ratios])
            if name in SPECIES:
                print(f"{name:6} L80 Kintera/KB = {ratios[3]:.5g}")
    high = np.ix_(levels >= 60, indices[1:])
    error = np.abs(np.log10(final[high] / initial[high]))
    print(
        f"L60–90 median |log10(Kintera/KB)| excluding CH4 = {np.median(error):.5f} dex"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE / "output/coeff1")
    parser.add_argument(
        "--pin-ch4",
        action="store_true",
        help="Hold the entire CH4 profile for comparison",
    )
    parser.add_argument(
        "--substeps",
        type=int,
        default=1,
        help="Equal subdivisions of each historical step",
    )
    parser.add_argument(
        "--single",
        action="store_true",
        help="Use one linearization per step for comparison",
    )
    parser.add_argument(
        "--extra-steps",
        type=int,
        default=0,
        help="Append steps of 1e7 seconds after the comparison",
    )
    parser.add_argument(
        "--radial",
        action="store_true",
        help="Change only gravity in the historical run",
    )
    parser.add_argument(
        "--ions",
        action="store_true",
        help="Couple local Cheng cations to the neutral column",
    )
    parser.add_argument("--spectrum", choices=SPECTRA, default="base")

    parser.add_argument(
        "--haze",
        choices=MODES,
        help="Enable terminal aerosol sinks and select the ion network",
    )
    parser.add_argument(
        "--ion-sticking",
        type=float,
        default=1.0,
        help="Fraction of C8+ ion pairs retained as particles",
    )
    args = parser.parse_args()
    run(
        args.output_dir,
        pin_ch4=args.pin_ch4,
        substeps=args.substeps,
        single=args.single,
        extra_steps=args.extra_steps,
        radial=args.radial,
        ions=args.ions,
        spectrum=args.spectrum,
        haze=args.haze,
        ion_sticking=args.ion_sticking,
    )
