"""Compare paired moses00 runs and write the last-step rates to uv.csv."""

import argparse
import csv
from pathlib import Path

import numpy as np
from run_transport import RADIUS_CM, SPECTRA


def column_weights(altitude_km):
    """COEFF1 shell volumes per surface area, including end-node averaging."""
    z = altitude_km * 1e5
    faces = np.r_[z[0], (z[:-1] + z[1:]) / 2, z[-1]]
    r = RADIUS_CM + z
    r[0] += (z[1] - z[0]) / 4
    r[-1] -= (z[-1] - z[-2]) / 4
    weights = np.diff(faces) * (r / RADIUS_CM) ** 2
    weights[[1, -2]] += weights[[0, -1]] / 4
    weights[[0, -1]] *= 0.75
    return weights


def measure(data):
    z = data["altitude_km"]
    w = column_weights(z)
    prod = data["prod_source"]
    benzene = data["c_kintera"][:, list(data["species"]).index("C6H6")]
    result = {
        "elapsed_s": data["steps"].sum(),
        "prod_cm-2_s-1": prod @ w,
        "prod_fraction_below_500km": (prod * (z < 500)) @ w / (prod @ w),
        "C6H6_above_800km_cm-2": (benzene * (z >= 800)) @ w,
    }
    if "c_ions" in data:
        electron = data["electron_density"]
        np.testing.assert_allclose(electron, data["c_ions"].sum(-1), rtol=1e-13)
        pairs = data["ion_production"] @ w
        result.update(
            {
                "pairs_cm-2_s-1": pairs,
                "recombination_cm-2_s-1": data["recombination"] @ w,
                "charge_budget_relative_error": abs(data["charge_budget_error"])
                @ w
                / pairs,
                "electron_peak_cm-3": electron.max(),
                "electron_peak_km": z[electron.argmax()],
                "ion_C6H6_gross_cm-2_s-1": data["ion_benzene_source"] @ w,
                "ion_C6H6_net_cm-2_s-1": data["ion_benzene_net"] @ w,
            }
        )
    return result


def summarize(root, spectra):
    rows = []
    for network in ("neutral", "ions"):
        for spectrum in spectra:
            path = root / f"{network}-{spectrum}" / "profiles.npz"
            with np.load(path) as data:
                if str(data["spectrum"]) != spectrum or ("c_ions" in data) != (
                    network == "ions"
                ):
                    raise ValueError(f"Wrong spectrum or network in {path}")
                if not rows:
                    reference = {
                        k: data[k] for k in ("steps", "altitude_km", "c_kb", "pins")
                    }
                for k, value in reference.items():
                    np.testing.assert_array_equal(data[k], value)
                row = measure(data)
            if spectrum == "base":
                base = row["prod_cm-2_s-1"]
            ratio = row["prod_cm-2_s-1"] / base
            print(
                f"{network:7} {spectrum:4}  PROD {row['prod_cm-2_s-1']:.6g}  relative {ratio:.5f}"
            )
            rows.append(
                {
                    "network": network,
                    "spectrum": spectrum,
                    "relative_prod": ratio,
                    **row,
                }
            )
    with (root / "uv.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[-1].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--euv-only", action="store_true", help="Use just base and EUV pairs"
    )
    args = parser.parse_args()
    summarize(args.root, ("base", "euv") if args.euv_only else SPECTRA)
