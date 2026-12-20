"""Plot the eight Titan profiles alongside the Cassini and Huygens data."""

import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator

HERE = Path(__file__).resolve().parent
OBS = HERE / "data/observations"
SPECIES = ("CH4", "C2H2", "C2H4", "C2H6", "C3H8", "C4H2", "HCN", "HC3N")


def load_cirs(species):
    path = OBS / "Titan_CIRS_Vinatier09" / "3.5" / species
    rows = [line.split() for line in path.read_text().splitlines()]
    data = np.array(
        [r for r in rows if len(r) == 6 and r[0].replace(".", "").isdigit()],
        dtype=float,
    )
    return data[:, 0], data[:, 3], data[:, 4], data[:, 5]


def load_inms_ch4():
    """Bin CH4 / (N2 + CH4 + H2) in 75 km intervals as in UM-TITAN."""
    alt, mr = [], []
    with (OBS / "INMS_CH4_Magee2009.csv").open(newline="") as f:
        rows = csv.reader(f)
        next(rows)
        for row in rows:
            try:
                z, n2, ch4, h2 = (float(row[i]) for i in (2, 3, 5, 7))
            except (ValueError, IndexError):
                continue
            total = n2 + ch4 + h2
            if total > 0 and 950 < z < 1500:
                alt.append(z)
                mr.append(ch4 / total)
    alt, mr = np.array(alt), np.array(mr)
    bins = []
    for lo in range(950, 1500, 75):
        values = mr[(alt >= lo) & (alt < lo + 75)]
        if len(values) > 5:
            bins.append((lo + 37.5, np.median(values), values.std()))
    return np.array(bins).T


def plot(output, historical=None):
    with np.load(output / "profiles.npz") as d:
        names = d["species"].tolist()
        z = d["altitude_km"]
        kb = d["c_kb"] / d["density"][:, None]
        kt = d["c_kintera"] / d["density"][:, None]
        steps = len(d["steps"]) if "steps" in d else 60
        levels = d["levels"] if "levels" in d else np.arange(len(z))
    if historical is not None:
        with np.load(historical / "profiles.npz") as old:
            np.testing.assert_array_equal(names, old["species"])
            np.testing.assert_array_equal(
                kb, old["c_kb"][levels] / old["density"][levels, None]
            )
            previous = old["c_kintera"][levels] / old["density"][levels, None]

    fig, axes = plt.subplots(2, 4, figsize=(15.5, 8.6), sharey=True)
    legend = {}
    for ax, sp in zip(axes.flat, SPECIES):
        if sp == "CH4":
            ax.fill_betweenx(
                [90, 140],
                1.39e-2,
                1.57e-2,
                color="#28814b",
                alpha=0.5,
                label="Huygens GCMS (Niemann et al. 2010)",
            )
            alt, q, err = load_inms_ch4()
            ax.errorbar(
                q,
                alt,
                xerr=err,
                fmt="^",
                color="#7750a0",
                ms=5,
                lw=1,
                capsize=2,
                label="Cassini INMS (Magee et al. 2009)",
            )
        else:
            alt, q, low, high = load_cirs(sp)
            ax.fill_betweenx(
                alt,
                low,
                high,
                color="0.65",
                alpha=0.55,
                lw=0,
                label="Cassini CIRS (Vinatier et al. 2009)",
            )
            ax.plot(q, alt, "-", color="0.25", lw=1.3)

        i = names.index(sp)
        # Use the same common mask as the historical eight-panel comparison.
        mask = (kb[:, i] > 1e-15) & (kt[:, i] > 0)
        if historical is not None:
            valid = mask & (previous[:, i] > 0)
            ax.plot(
                previous[valid, i],
                z[valid],
                "--",
                color="#bd731b",
                lw=1.7,
                label="Kintera (historical, CH₄ fixed)",
            )
        ax.plot(kb[mask, i], z[mask], color="#154a78", lw=2.3, label="KINETICS-base")
        ax.plot(
            kt[mask, i],
            z[mask],
            "o",
            color="#cf3731",
            ms=3.8,
            mfc="none",
            mew=1.1,
            label="Kintera" if historical is None else "Kintera (COEFF1)",
        )
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(LogLocator(numticks=7))
        ax.set_title("".join(f"$_{s}$" if s.isdigit() else s for s in sp), fontsize=14)
        ax.set_xlabel("Mixing ratio")
        ax.grid(alpha=0.24, which="major")
        if historical is None:
            ax.set_ylim(60, 1450)
        else:
            ax.set_ylim(40, 1550)
        handles, labels = ax.get_legend_handles_labels()
        legend.update(zip(labels, handles))

    for ax in axes[:, 0]:
        ax.set_ylabel("Altitude (km)")
    keys = sorted(legend, key=lambda label: not label.startswith("K"))
    fig.legend(
        [legend[k] for k in keys],
        keys,
        loc="lower center",
        ncol=5 if historical is None else 3,
        fontsize=10,
        frameon=False,
        bbox_to_anchor=(0.5, 0.005),
    )
    fig.suptitle(
        f"Titan atmospheric composition after {steps} steps with the moses00 network",
        fontsize=16,
    )
    fig.tight_layout(rect=(0, 0.045 if historical is None else 0.085, 1, 0.99))
    for ext in ("png", "pdf"):
        fig.savefig(output / f"fig_titan_ss_match.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote the comparison figure to {output}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE / "output")
    parser.add_argument(
        "--historical-dir", type=Path, help="Overlay the original 91-level calculation"
    )
    args = parser.parse_args()
    plot(args.output_dir, args.historical_dir)
