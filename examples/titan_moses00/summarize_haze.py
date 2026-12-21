"""Compare haze mass sources for matched spectra from run_transport.py."""

import argparse
import csv
from pathlib import Path

import numpy as np
from haze import FAMILIES
from run_transport import SPECTRA
from summarize_uv import column_weights


def measure_haze(data, retention, dinitrile_retention=0.0):
    """Return total and family rates in g cm^-2 s^-1 per Titan surface area."""
    z = data["altitude_km"]
    w = column_weights(z)
    step = data["steps"]
    source = data["haze_sources"]
    if list(data["haze_families"]) != list(FAMILIES) or source.shape != (
        len(step),
        len(z),
        len(FAMILIES),
    ):
        raise ValueError(
            "Expected per-step mass production by family on the COEFF1 grid"
        )
    if not np.isfinite(source).all() or (source < 0).any():
        raise ValueError("Invalid mass source")
    gas_rate = 0.0
    if "dinitrile_source" in data:
        gas = data["dinitrile_source"]
        if (
            gas.shape != source.shape[:-1]
            or not np.isfinite(gas).all()
            or (gas < 0).any()
        ):
            raise ValueError("Invalid gas-phase dinitrile source")
        gas_rate = w @ gas[-1]
        source = source.copy()
        source[..., FAMILIES.index("nitrile")] += gas * dinitrile_retention
    column = w @ source
    total = column @ retention
    # A passive bulk reservoir starts empty. There is no sedimentation or
    # return to gas. Integrate accepted end-of-step sources by backward Euler.
    mass = step @ total
    pairs = w @ data["ion_production"]
    ions = data["c_ions"]
    charge = data["ion_charge"]
    electron = data["electron_density"]
    np.testing.assert_allclose(electron, ions @ charge, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        data["primary_pairs"] + data["secondary_pairs"], data["ion_production"]
    )
    if electron.min() < -1e-12 or ions.min() < 0 or max(data["changes"]) >= 1e-6:
        raise ValueError("Invalid charged state or unconverged solution")
    near = np.abs(step.cumsum() - 1e7).argmin()
    result = {
        "haze_g_cm-2_s-1": total[-1],
        "mass_g_cm-2": mass,
        "dinitrile_gas_source_g_cm-2_s-1": gas_rate,
        "dinitrile_retention": dinitrile_retention
        if "dinitrile_source" in data
        else "",
        "average_g_cm-2_s-1": mass / step.sum(),
        "elapsed_s": step.sum(),
        "near_1e7_s": step.cumsum()[near],
        "near_1e7_g_cm-2_s-1": total[near],
        "above_800km_g_cm-2_s-1": (w * (z >= 800)) @ source[-1] @ retention,
        "fraction_below_500km": (w * (z < 500)) @ source[-1] @ retention / total[-1]
        if total[-1]
        else "",
        "prod_cm-2_s-1": w @ data["prod_source"],
        "primary_cm-2_s-1": w @ data["primary_pairs"],
        "impact_cm-2_s-1": w @ data["secondary_pairs"],
        "mutual_cm-2_s-1": w @ data["mutual_neutralization"],
        "dea_cm-2_s-1": w @ data["dissociative_attachment"],
        "electron_peak_cm-3": electron.max(),
        "anion_peak_cm-3": ions[:, charge < 0].sum(axis=1).max(),
        "positive_budget_error": w @ np.abs(data["charge_budget_error"]) / pairs
        if pairs
        else "",
        "electron_budget_error": w @ np.abs(data["electron_budget_error"]) / pairs
        if pairs
        else "",
    }
    for family, rate, efficiency in zip(FAMILIES, column[-1], retention):
        result[family + "_retention"] = efficiency
        result[family + "_g_cm-2_s-1"] = rate * efficiency
    return result


def summarize(root, retention, dinitrile_retention=0.0):
    if not 0 <= dinitrile_retention <= 1:
        raise ValueError("Dinitrile retention must be between zero and one")
    retention = np.asarray(retention)
    if retention.shape != (len(FAMILIES),) or not np.all(
        (retention >= 0) & (retention <= 1)
    ):
        raise ValueError("Retention fractions must be between zero and one")
    groups = {}
    reference = None
    for path in sorted(root.glob("*/profiles.npz")):
        with np.load(path) as data:
            if "haze_mode" not in data:
                continue
            if reference is None:
                reference = {
                    k: data[k]
                    for k in ("altitude_km", "c_kb", "pins", "temperature", "density")
                }
            for k, v in reference.items():
                np.testing.assert_array_equal(data[k], v)
            key = (
                str(data["haze_mode"]),
                float(data["ion_sticking"]),
                len(data["steps"]),
            )
            spectrum = str(data["spectrum"])
            steps, group = groups.setdefault(key, (data["steps"], {}))
            np.testing.assert_array_equal(steps, data["steps"])
            if spectrum in group:
                raise ValueError(f"Duplicate run for {key} {spectrum}")
            group[spectrum] = measure_haze(data, retention, dinitrile_retention)
    if not groups:
        raise ValueError("No haze output under the specified directory")
    rows = []
    for (mode, sticking, nsteps), (_, group) in sorted(groups.items()):
        if "base" not in group:
            raise ValueError(
                f"Missing matched base for {mode}, sticking {sticking}, {nsteps} steps"
            )
        for spec in SPECTRA:
            if spec not in group:
                continue
            row = group[spec]
            ratios = {}
            for k in ("haze", "average", "near_1e7", "above_800km"):
                col = k + "_g_cm-2_s-1"
                ratios["relative_" + k] = (
                    row[col] / group["base"][col] if group["base"][col] else ""
                )
            rows.append(
                {
                    "mode": mode,
                    "ion_sticking": sticking,
                    "steps": nsteps,
                    "spectrum": spec,
                    **ratios,
                    **row,
                }
            )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--retention",
        type=float,
        nargs=4,
        default=[1.0] * 4,
        metavar=FAMILIES,
        help="Fraction of terminal material entering particles, by family",
    )
    parser.add_argument(
        "--dinitrile-retention",
        type=float,
        default=0.0,
        help="Fraction of C4H2N2 fed to the nitrile pool in dinitrile mode only",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = summarize(args.root, np.array(args.retention), args.dinitrile_retention)
    with (args.output or args.root / "haze.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        ratio = row["relative_haze"]
        relative = f"{ratio:.5f} x base" if ratio != "" else "zero base"
        print(
            f"{row['mode']:8} {row['ion_sticking']:.2f} {row['steps']:3d} {row['spectrum']:4} "
            f"{row['haze_g_cm-2_s-1']:.5g} g cm^-2 s^-1   {relative}"
        )
