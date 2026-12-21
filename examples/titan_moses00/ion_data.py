"""Select the Cheng channels compatible with the moses00 neutral inventory."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np
from kintera.kinetics_base.titan.parsing import (
    _parse_kinetics_base_catalog,
    _parse_kinetics_base_cross_section_on_flux,
    _parse_kinetics_base_equation,
    _parse_kinetics_base_flux,
)
from run_moses00 import CATALOG, CROSS, MODEL, PUN

TABLE = MODEL / "kindata/cheng_ions.csv"


def primary_channels(meta, species):
    """Return (parent, products, partial cross section) on the moses00 grid."""
    opacity = meta[0].parameters["total_cross_section_by_species"]
    flux = _parse_kinetics_base_flux(MODEL / "flux2atmos.inp")
    channels = []
    for equation, filename in _parse_kinetics_base_catalog(CATALOG):
        # Use only total primary branches. Electron energy bins overlap them.
        if equation.split()[-1] != "E":
            continue
        a, b = _parse_kinetics_base_equation(equation)
        if len(a) != 1 or a[0] not in opacity or not set(a + b) <= species:
            continue
        if sum(name.endswith("+") for name in b) != 1:
            continue
        data = _parse_kinetics_base_cross_section_on_flux(CROSS / filename, flux)
        xs = data[2] * np.asarray(opacity[a[0]]) if 2 in data else np.asarray(data[0])
        if np.any(xs > 0):
            channels.append((a[0], b + ["E"], xs.copy()))

    # Preserve the neutral reference. If independent data sets overbook a
    # bin, allocate only the remaining absorption to the ion branches.
    for parent in {c[0] for c in channels}:
        available = np.array(opacity[parent], dtype=float)
        for t in meta:
            if t.reactants == [parent] and parent not in t.products:
                available -= t.parameters["cross_section"]
        partials = [xs for p, _, xs in channels if p == parent]
        total = sum(partials)
        fraction = np.clip(available / np.maximum(total, 1e-100), 0, 1)
        for xs in partials:
            xs *= fraction
    return [(p, b, xs) for p, b, xs in channels if xs.any()]


def closure(seed, reactions):
    reachable = set(seed)
    while True:
        previous = len(reachable)
        for a, b in reactions:
            if set(a) <= reachable:
                reachable.update(b)
        if len(reachable) == previous:
            return reachable


def extract(path, meta, output):
    """Regenerate the binary reaction subset from the optional upstream PUN."""
    import kintera as kt

    pun = kt.parse_kinetics_base_pun(str(path))
    names = {s.id: s.name for s in pun.species}
    atoms = {}
    for s in pun.species:
        h, ar, c, o, n, p, an, e = s.composition
        atoms[s.name] = (h, ar, c, o, n + an, p, e)
    ions = {s for s in atoms if s.endswith("+")}
    neutral = {s.name for s in kt.parse_kinetics_base_pun(str(PUN)).species}
    neutral -= {"PROD", "U", "V", "M", "JDUST", "THOLIN"}
    neutral = {s for s in neutral if not s.endswith("CON")} & atoms.keys()
    allowed = neutral | ions | {"E"}

    def total(side):
        return tuple(map(sum, zip(*(atoms[s] for s in side))))

    candidates = []
    skipped = Counter()
    for r in pun.reactions:
        a = [names[i] for i in r.reactant_ids]
        b = [names[i] for i in r.product_ids]
        k = r.rate_blocks[0]
        if len(a) != 2 or len(ions.intersection(a)) != 1 or k.A <= 0:
            continue
        # The H2CN PUN lists A=1 cm^3/s for channel 1705, over nine
        # orders above the other C+ + C3H6 branches. Do not guess an exponent.
        if r.id == 1705 and k.A == 1:
            skipped["unverified unit rate"] += 1
        elif not set(a + b) <= allowed:
            skipped["unavailable species"] += 1
        elif total(a) != total(b):
            skipped["unbalanced"] += 1
        elif k.D or k.E or k.F or any(q.A for q in r.rate_blocks[1:]):
            skipped["other rate law"] += 1
        else:
            candidates.append((r.id, a, b, k))

    # Every retained cation needs a direct electron sink. NH4+ would
    # otherwise accumulate because NH3 and NH2 are absent from moses00.
    removable = neutral | {"E"}
    for _, a, b, _ in candidates:
        if "E" in a and set(b) <= neutral:
            removable.update(a)
    photo = primary_channels(meta, removable)
    for parent, products, _ in photo:
        if total([parent]) != total(products):
            raise ValueError(f"Unbalanced primary channel for {parent}")
    seed = neutral | {s for _, products, _ in photo for s in products}
    reachable = closure(
        seed, [(a, b) for _, a, b, _ in candidates if set(b) <= removable]
    )
    rows = [(i, a, b, k) for i, a, b, k in candidates if set(a + b) <= reachable]
    with output.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["id", "reactants", "products", "A", "b", "C", "Tmin"])
        for i, a, b, k in rows:
            writer.writerow([i, " ".join(a), " ".join(b), k.A, k.b, k.C, k.Tmin])
    print(skipped, len(candidates) - len(rows), "outside closure")
    print(
        len(rows),
        "binary reactions,",
        len(reachable & ions),
        "cations,",
        len(photo),
        "photo branches",
    )


if __name__ == "__main__":
    import torch
    from run_transport import TitanConfig, active_case, set_titan_config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pun", type=Path)
    parser.add_argument("--output", type=Path, default=TABLE)
    args = parser.parse_args()
    torch.set_default_dtype(torch.float64)
    set_titan_config(
        TitanConfig(photo_allow_radicals=True, disable_chemb_overrides=True)
    )
    _, _, sources, _ = active_case(False)
    extract(args.pun, sources[0]._photo_meta, args.output)
