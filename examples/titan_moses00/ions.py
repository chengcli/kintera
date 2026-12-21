"""Local photochemistry with an optional negative-ion and aerosol extension."""

import csv

import numpy as np
import torch
from haze import ANIONS, WITH_ANIONS, Haze
from ion_data import TABLE, primary_channels
from kintera.atm2d.source import LocalSourceLinearization
from kintera.kinetics_base.titan.physics import _pun_rate_constant


class IonColumn:
    """Time-dependent ions on the fixed-temperature moses00 column.

    All ions are singly charged. Eliminate electrons by charge neutrality
    and eliminate ion corrections locally before solving neutral transport.
    """

    def __init__(self, ts, core, *, haze=None, sticking=1.0):
        self.core = core
        self.n = len(ts.species)
        temp = ts.state.temperature
        with TABLE.open() as f:
            rows = list(csv.DictReader(f))
        binary = [(r["reactants"].split(), r["products"].split()) for r in rows]
        self.names = sorted({s for a, b in binary for s in a + b if s.endswith("+")})
        self.npos = len(self.names)
        if haze in WITH_ANIONS:
            self.names.extend(ANIONS)
        self.charge = temp.new_ones(len(self.names))
        self.charge[self.npos :] = -1
        species = [*ts.species, *self.names, "E"]
        self.density = temp.new_zeros((*temp.shape, len(self.names)))
        photo = primary_channels(core._photo_meta, set(species))
        if (self.npos, len(photo), len(rows)) != (46, 24, 715):
            raise ValueError("Incomplete Cheng ion network for moses00")
        self.nprimary = len(photo)
        self.k = torch.stack(
            [_pun_rate_constant(r, temp, ts.density) for r in rows], -1
        )
        self.haze = None
        if haze:
            self.haze = Haze(haze, sticking, species, ts, core, photo, binary, self.k)
            binary.extend(self.haze.new_binary)
            self.k = torch.cat((self.k, torch.stack(self.haze.rates, -1)), -1)
        self.xs = temp.new_tensor(np.stack([xs for _, _, xs in photo]))
        reactions = [([a], b) for a, b, _ in photo] + binary
        self.stoich = temp.new_zeros((len(reactions), len(species)))
        for r, (a, b) in enumerate(reactions):
            for s in a:
                self.stoich[r, species.index(s)] -= 1
            for s in b:
                self.stoich[r, species.index(s)] += 1
        if not torch.equal(
            self.stoich[:, self.n : -1] @ self.charge, self.stoich[:, -1]
        ):
            raise ValueError("Unbalanced charge in ion reactions")
        self.first = torch.tensor(
            [species.index(a[0]) for a, _ in reactions], device=temp.device
        )
        self.second = torch.tensor(
            [species.index(a[1]) for a, _ in binary], device=temp.device
        )
        self.loss = (-self.stoich[:, self.n : self.n + self.npos].sum(-1)).clamp_min(0)
        self.benzene = self.stoich[:, species.index("C6H6")].clamp_min(0)

    @property
    def electrons(self):
        return (self.density * self.charge).sum(-1)

    def linearize(self, state):
        """Mass-action derivatives at fixed actinic flux, including d[e]/d[ion]."""
        electron = self.electrons.unsqueeze(-1)
        y = torch.cat((state.concentration, self.density, electron), -1)
        flux = self.core.actinic_flux(state)
        if flux is None:
            raise ValueError("Photoionization requires the moses00 actinic flux")
        j = flux @ self.xs.T
        dfirst = torch.cat((j, self.k * y.index_select(-1, self.second)), -1)
        first = y.index_select(-1, self.first)
        rate = dfirst * first
        p = len(self.xs)
        dsecond = self.k * first[..., p:]
        deriv = y.new_zeros((*rate.shape, y.size(-1)))
        deriv.scatter_(
            -1, self.first.expand_as(rate).unsqueeze(-1), dfirst.unsqueeze(-1)
        )
        deriv[..., p:, :].scatter_add_(
            -1, self.second.expand_as(dsecond).unsqueeze(-1), dsecond.unsqueeze(-1)
        )
        stoich = self.stoich[:, :-1]
        jac = stoich.T @ deriv
        tendency = rate @ stoich
        self.primary = rate[..., : self.nprimary].sum(-1)
        self.pairs = self.primary
        if self.haze:
            self.secondary, self.dea = self.haze.impact.apply(
                self.haze.mode, flux, y, tendency, jac
            )
            self.pairs = self.primary + self.secondary
            self.haze.terminal = rate[..., p:] @ self.haze.weights
            self.haze.gas_source = rate[..., p:] @ self.haze.volatile
            self.mutual = rate @ (self.loss * (self.stoich[:, -1] == 0))
        jac[..., self.n : -1] += jac[..., -1:] * self.charge
        self.recombination = rate @ self.loss
        self.benzene_source = rate @ self.benzene
        return LocalSourceLinearization(tendency=tendency, jacobian=jac[..., :-1])

    def eliminate(self, state, chem, dt, start):
        """Schur complement for the coupled backward Euler step.

        With no ion transport the endpoint weights multiply both storage
        and sources, so they cancel in the ion equations. The neutral
        solver applies its usual endpoint weights to the reduced system.
        """
        local = self.linearize(state)
        n = self.n
        j = local.jacobian
        eye = torch.eye(len(self.names), dtype=j.dtype, device=j.device)
        rhs = (start - self.density) / dt + local.tendency[..., n:]
        response = torch.linalg.solve(
            eye / dt - j[..., n:, n:],
            torch.cat((rhs.unsqueeze(-1), j[..., n:, :n]), -1),
        )
        feedback = j[..., :n, n:] @ response
        reduced = LocalSourceLinearization(
            tendency=chem.tendency + local.tendency[..., :n] + feedback[..., 0],
            jacobian=chem.jacobian + j[..., :n, :n] + feedback[..., 1:],
        )
        return reduced, response

    def update(self, response, correction):
        trial = (
            self.density
            + response[..., 0]
            + (response[..., 1:] @ correction.unsqueeze(-1)).squeeze(-1)
        )
        if not torch.isfinite(trial).all():
            raise FloatingPointError("Non-finite ion density")
        new = trial.clamp_min(0)
        change = (
            (new - self.density).abs() / (torch.maximum(new, self.density) + 1e-12)
        ).max()
        self.density = new
        return float(change), float(trial.min())

    def profiles(self):
        data = {}
        if self.haze:
            from haze import FAMILIES

            data = {
                "haze_mode": self.haze.mode,
                "ion_sticking": self.haze.sticking,
                "haze_families": np.array(FAMILIES),
                "ion_charge": self.charge.numpy(),
                "primary_pairs": self.primary[0].numpy(),
                "secondary_pairs": self.secondary[0].numpy(),
                "mutual_neutralization": self.mutual[0].numpy(),
                "dissociative_attachment": self.dea[0].numpy(),
            }
        return {
            **data,
            "ion_species": np.array(self.names),
            "c_ions": self.density[0].numpy(),
            "electron_density": self.electrons[0].numpy(),
            "ion_production": self.pairs[0].numpy(),
            "recombination": self.recombination[0].numpy(),
            "ion_benzene_source": self.benzene_source[0].numpy(),
        }
