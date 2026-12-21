"""Reduced gas-to-particle sources and photoelectron deposition for moses00.

All k in cm^3/s, number densities in cm^-3 and masses in g. See HAZE.md
for sources, assumptions and the distinction between precursors and particles.
"""

import re
from collections import defaultdict

import numpy as np
import torch

AMU = 1.66053906660e-24
FAMILIES = ("polyyne", "aromatic", "nitrile", "ion_pair")
MODES = ("neutral", "primary", "impact", "full", "dinitrile")
WITH_ANIONS = ("full", "dinitrile")
# Electron affinity in eV, radiative attachment at 300 K, H detachment.
# Vuitton et al. (2009), Tables 1–3.
ANIONS = {
    "C2H-": (3.0, 2e-15, 1.6e-9),
    "C4H-": (3.6, 1.1e-8, 8.3e-10),
    "C6H-": (3.8, 6.2e-8, 5e-10),
    "CN-": (3.8, 1e-14, 1.3e-9),
    "C3N-": (4.6, 2.6e-10, 1e-9),
}
# Proton transfer to the carbon chain or nitrile anion on the right.
TRANSFER = (
    ("C2H-", "C4H-", 1.5e-9),
    ("C2H-", "C6H-", 2.3e-9),
    ("C2H-", "CN-", 3.9e-9),
    ("C2H-", "C3N-", 2.5e-9),
    ("C4H-", "C6H-", 1.8e-9),
    ("C4H-", "CN-", 2e-9),
    ("C4H-", "C3N-", 2e-9),
    ("C6H-", "CN-", 1.9e-9),
    ("C6H-", "C3N-", 1.8e-9),
    ("CN-", "C3N-", 4.6e-9),
)
ACID = {"C2H-": "C2H2", "C4H-": "C4H2", "C6H-": "C6H2", "CN-": "HCN", "C3N-": "HC3N"}


def atoms(name):
    """C, H and N for the organic reactants routed to the terminal pools."""
    result = np.zeros(3, dtype=int)
    for element, count in re.findall(r"([CHN])(\d*)", name):
        result["CHN".index(element)] += int(count or 1)
    return result


def mass(composition):
    return AMU * (composition @ np.array([12.011, 1.008, 14.007]))


def dinitrile_rate(temp):
    """Sum of H-elimination channels 1a–1c from Table 3 of ACS jp2c01802."""
    if temp.min() < 51 or temp.max() > 300:
        raise ValueError("Dinitrile fit here covers the Titan grid from 51 to 300 K")
    t = temp / 300.0
    return torch.where(
        temp <= 150,
        2.94e-11 * t**0.18 + 1.66e-11 * t**0.25 + 1.44e-13 * t**0.89,
        2.95e-11 * t**0.18 + 1.61e-11 * t**0.36 + 1.08e-13 * t**1.89,
    )


class Haze:
    """Compile extra gas sinks and map each product to one mass reservoir."""

    def __init__(self, mode, sticking, species, ts, core, photo, binary, k):
        if mode not in MODES or not 0 <= sticking <= 1:
            raise ValueError("Invalid haze mode or ion sticking probability")
        self.mode = mode
        self.sticking = sticking
        self.core = core
        self.ts = ts
        temp = ts.state.temperature
        wave = np.array(core._photo_meta[0].parameters["wavelengths"])
        self.impact = Photoelectrons(wave, photo, species, temp)
        self.sinks = {}
        self.rates = []
        self.new_binary = []

        def add(a, b, rate, family=None):
            if family:
                # Solid products have no gas-phase reverse channel.
                solid = sum(atoms(s) for s in a) - sum(atoms(s) for s in b)
                self.sinks[len(binary) + len(self.rates)] = (family, solid)
            self.new_binary.append((a, b))
            self.rates.append(torch.ones_like(temp) * rate)

        # Ethynyl addition, followed by terminal retention of C8H6.
        add(["C2H", "C6H6"], ["H"], 3.28e-10 * (temp / 298) ** -0.18, "aromatic")
        # Wilson & Atreya (2003), Table 1. Count the entire polymer product.
        add(
            ["CN", "C2N2"], [], 2.19e-21 * temp**2.7 * torch.exp(-770 / temp), "nitrile"
        )
        if mode == "dinitrile":
            # Route C4H2N2 to an unresolved gas reservoir and return H.
            add(["CN", "C2H3CN"], ["H"], dinitrile_rate(temp), "volatile")
        else:
            add(["CN", "C2H3CN"], [], 4.23e-11, "nitrile")
        add(["CN", "C4N2"], [], 5.4e-13, "nitrile")
        if mode in WITH_ANIONS:
            for anion, (ea, attach, detach) in ANIONS.items():
                radical = anion[:-1]
                add(
                    [radical, "E"],
                    [anion],
                    attach if anion == "CN-" else attach * (temp / 300) ** -0.5,
                )
                add([anion, "H"], [ACID[anion], "E"], detach)
                photo.append(
                    (
                        anion,
                        [radical, "E"],
                        1e-17 * np.sqrt(np.clip(1 - ea * wave / 12398.42, 0, 1)),
                    )
                )
            for left, right, rate in TRANSFER:
                add([left, ACID[right]], [right, ACID[left]], rate)
            add(["C2H-", "C2H2"], ["C4H-", "H2"], 1e-12)
            add(["C4H-", "C2H2"], ["C6H-", "H2"], 1e-12)

            # Allocate mutual neutralization once per ion pair. For fragments
            # use the cation's normalized recombination branching fractions.
            branches = defaultdict(list)
            for j, (a, b) in enumerate(binary):
                if "E" in a:
                    branches[next(s for s in a if s != "E")].append((b, k[..., j]))
            for cation, channels in branches.items():
                total = sum(rate for _, rate in channels)
                for anion in ANIONS:
                    retained = (
                        sticking if (atoms(cation) + atoms(anion))[0] >= 8 else 0.0
                    )
                    if retained:
                        add([cation, anion], [], 1e-7 * retained, "ion_pair")
                    if retained < 1:
                        for products, rate in channels:
                            add(
                                [cation, anion],
                                [*products, anion[:-1]],
                                1e-7 * (1 - retained) * rate / total,
                            )

        if mode == "neutral":
            photo[:] = [(a, b, np.zeros_like(xs)) for a, b, xs in photo]
        # The six large-polyyne sinks already exist in moses00. Use their
        # actual rates, including zero rates, without consuming them twice.
        self.poly = temp.new_zeros(core.nrxn)
        for j, rx in enumerate(core.options.reactions()):
            left, right = rx.equation().split(" => ")
            if right == "PROD":
                formula = sum(atoms(s) for s in left.split(" + "))
                if formula[0] >= 10:
                    self.poly[j] = mass(formula)
        if self.poly.count_nonzero() != 6:
            raise ValueError("Unexpected moses00 polyyne reactions")
        self.weights = temp.new_zeros((len(binary) + len(self.rates), len(FAMILIES)))
        self.volatile = temp.new_zeros(len(self.weights))
        for j, (family, solid) in self.sinks.items():
            if family == "volatile":
                self.volatile[j] = mass(solid)
            else:
                self.weights[j, FAMILIES.index(family)] = mass(solid)

    def sources(self, state):
        """Last linearization's four mass fluxes on the accepted state."""
        core = self.core
        cc = torch.zeros_like(state.concentration)
        cc[..., core._ts_to_core] = state.concentration
        extra = {
            "number_density": self.ts.density,
            "kf_override": cc.new_full((*cc.shape[:-1], core.nrxn), float("nan")),
        }
        rates, *_ = core.kin.forward_with_rate_constants(
            state.temperature, state.pressure, cc, extra
        )
        source = self.terminal.clone()
        source[..., 0] = rates @ self.poly
        return source


class Photoelectrons:
    """Local N2 impact yield and one-pass dissociative attachment to HCN."""

    def __init__(self, wave, photo, species, temp):
        self.n2 = species.index("N2")
        self.hcn = species.index("HCN")
        self.impact_stoich = temp.new_zeros(len(species))
        self.impact_stoich[[self.n2, species.index("N2+"), species.index("E")]] = (
            temp.new_tensor([-1, 1, 1])
        )
        self.dea_stoich = temp.new_zeros(len(species))
        if "CN-" in species:
            self.dea_stoich[
                [self.hcn, species.index("E"), species.index("CN-"), species.index("H")]
            ] = temp.new_tensor([-1, -1, 1, 1])
        # Each branch has its own appearance energy, approximated by the
        # lowest-energy nonzero cross-section bin. Skip the zero wavelength.
        energy = np.divide(12398.42, wave, out=np.zeros_like(wave), where=wave > 0)
        kernels = np.zeros((len(wave), len(species), 2))
        for parent, _, xs in photo:
            positive = (xs > 0) & (wave > 0)
            excess = energy - energy[positive].min()
            kernels[:, species.index(parent), 0] += (
                xs * np.maximum(excess - 15.58, 0) / 34.1
            )
            kernels[:, species.index(parent), 1] += xs * (excess >= 1.85)
        self.kernels = temp.new_tensor(kernels.reshape(len(wave), -1))

    def apply(self, mode, flux, y, tendency, jac):
        """Add rates and their fixed-flux derivatives before folding in [e]."""
        zero = torch.zeros_like(y[..., 0])
        if mode != "impact" and mode not in WITH_ANIONS:
            return zero, zero
        d_pair, d_fast = (flux @ self.kernels).reshape(*y.shape, 2).unbind(-1)
        pair = (y * d_pair).sum(-1)
        tendency += pair[..., None] * self.impact_stoich[:-1]
        jac += self.impact_stoich[:-1, None] * d_pair.unsqueeze(-2)
        if mode == "impact":
            return pair, zero

        # Competing collision approximation. One opportunity near the HCN
        # resonance per fast electron. The effective stopping cross section
        # is a model parameter. The electron need not be a thermal electron.
        d_fast = d_fast + d_pair
        fast = (y * d_fast).sum(-1)
        ratio = 9.4e-18 / 1e-16
        denom = y[..., self.n2] + y[..., self.hcn] * ratio
        prob = y[..., self.hcn] * ratio / denom
        dea = fast * prob
        d_dea = d_fast * prob[..., None]
        d_dea[..., self.n2] -= dea / denom
        d_dea[..., self.hcn] += fast * ratio * (1 - prob) / denom
        tendency += dea[..., None] * self.dea_stoich[:-1]
        jac += self.dea_stoich[:-1, None] * d_dea.unsqueeze(-2)
        return pair, dea
