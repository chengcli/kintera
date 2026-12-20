"""Neutral Titan COEFF1 vertical diffusion on a KINETICS-base node grid.

Implements the zero-wind, zero thermal-diffusion-factor case in the public
UM-TITAN moses00 COEFF1.f90. All distances and fluxes use cgs units.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite

import torch

from ...atm2d.matrix import SparseSystemMatrix
from ...atm2d.pins import apply_pin_mask_as_dirichlet_rows
from ...atm2d.solver import solve_sparse_system
from ...atm2d.source import LocalSourceLinearization
from .models import KBTitanBoundaryEntry, KBTitanState
from .parsing import _normalize_kinetics_base_boundary_species
from .transport_diffusion import _cheng_diffusivity


def _end_weights(values: torch.Tensor) -> torch.Tensor:
    """KB integrates time and chemistry over half cells at the two ends."""
    out = values.clone()
    out[:, [0, -1]] = 0.75 * values[:, [0, -1]] + 0.25 * values[:, [1, -2]]
    return out


@dataclass
class TitanCoeff1:
    """Frozen transport operator and prescribed flux tendencies for one iterate."""

    matrix: SparseSystemMatrix
    flux: torch.Tensor

    def residual(self, concentration, chemistry):
        """Steady equation before applying fixed-species and Dirichlet rows."""
        return self.matrix.matvec(concentration) + self.flux + _end_weights(chemistry)

    def correction(
        self,
        dt: float,
        c0: torch.Tensor,
        iterate: torch.Tensor,
        chemistry: LocalSourceLinearization,
        density: torch.Tensor,
        pins: torch.Tensor,
    ) -> torch.Tensor:
        """Solve one linearized backward Euler correction, holding c0 fixed.

        The source contains local chemistry only. Flux and velocity conditions
        are included in COEFF1. Pinned entries must already have their target
        values, so their corrections are zero.
        """
        if not isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive and finite")
        jac = chemistry.jacobian
        n = self.matrix.nspecies
        eye = torch.eye(n, dtype=jac.dtype, device=jac.device)
        blocks = eye / dt - jac
        rhs = self.residual(iterate, chemistry.tendency) + _end_weights(
            (c0 - iterate) / dt
        )

        # Assemble W (I/dt - J) - T. Only the end rows of W differ from I.
        # Collect the neighbour blocks before scaling for two-node columns.
        extra = 0.25 * blocks[:, [1, -2]]
        blocks[:, [0, -1]] *= 0.75
        base = self.matrix.affine_with_identity(-1.0, 0.0).add_diagonal(blocks)
        coo = base.global_csr.to_sparse_coo()
        index = torch.arange(c0.numel(), device=c0.device).reshape_as(c0)
        col, end, i, j = extra.nonzero(as_tuple=True)
        rows = index[:, [0, -1]][col, end, i]
        cols = index[:, [1, -2]][col, end, j]
        indices = torch.cat([coo.indices(), torch.stack([rows, cols])], dim=1)
        values = torch.cat([coo.values(), extra[col, end, i, j]])

        # Equilibrate columns by abundance and rows by their largest magnitude.
        # The floor affects only the linear solve, never the physical profile.
        scale = iterate.clamp_min(1e-35) + density.unsqueeze(-1) * 1e-25
        row, column = indices
        values = values * scale.flatten()[column]
        norm = (
            torch.zeros_like(scale.flatten())
            .scatter_reduce_(0, row, values.abs(), reduce="amax")
            .clamp_min(torch.finfo(scale.dtype).tiny)
        )
        system = SparseSystemMatrix.from_coo(
            indices,
            values / norm[row],
            ncol=base.ncol,
            nlyr=base.nlyr,
            nspecies=n,
            dtype=jac.dtype,
            device=jac.device,
        )
        system, rhs = apply_pin_mask_as_dirichlet_rows(
            system, rhs / norm.reshape_as(scale), pins, torch.zeros_like(iterate)
        )
        return scale * solve_sparse_system(system, rhs)


def build_titan_coeff1(
    ts: KBTitanState,
    masses: torch.Tensor,
    *,
    radius_cm: float,
    boundaries: Sequence[KBTitanBoundaryEntry] = (),
    include_gravity: bool = True,
) -> TitanCoeff1:
    """Build the spherical Cheng COEFF1 operator on the active KB grid.

    The input density gradient already contains the effect of variable gravity.
    Disabling gravitational separation sets the mass ratio to one, leaving
    mixing-ratio diffusion. Zero masses mark non-gas entries in the mass mean.
    Fixed species can contribute to the mean but have no transport rows.
    """
    state = ts.state
    c = state.concentration
    z, dz = state.x1v, state.dx1v
    if not isfinite(radius_cm) or radius_cm <= 0 or not torch.all(radius_cm + z > 0):
        raise ValueError("Planet and shell radii must be positive")
    if state.nlyr < 2 or not torch.all(dz > 0):
        raise ValueError("COEFF1 requires at least two ascending nodes")
    faces = torch.cat((z[:1], 0.5 * (z[1:] + z[:-1]), z[-1:]))
    if not torch.allclose(faces, state.x1f):
        raise ValueError("COEFF1 needs half-width boundary cells (coeff1_grid=True)")
    n, temp, kzz = ts.density, state.temperature, ts.kzz
    if not (torch.all(n > 0) and torch.all(temp > 0) and torch.all(kzz >= 0)):
        raise ValueError(
            "Select only active levels with positive T and density and Kzz >= 0"
        )
    masses = masses.to(c)
    if masses.shape != (state.nspecies,):
        raise ValueError("Expected one mass per species")
    gas = torch.tensor(
        [
            s not in ("M", "JDUST", "PROD", "U", "V") and not s.endswith("CON")
            for s in ts.species
        ],
        device=c.device,
    ) & (masses >= 1)
    varying = torch.tensor(
        [s in ts.varying_species for s in ts.species], device=c.device
    )
    if not torch.all(masses[varying] >= 1):
        raise ValueError("Missing mass for a transported species")
    # AVGMAS uses the lower node, including the fixed background gases.
    bath = c[:, :-1, gas]
    mean = (bath * masses[gas]).sum(-1) / bath.sum(-1)
    if not torch.all(mean > 0):
        raise ValueError("Empty gas mixture at a transport interface")
    ratio = masses / mean.unsqueeze(-1) if include_gravity else 1.0
    tf = 0.5 * (temp[:, :-1] + temp[:, 1:])
    nf = 0.5 * (n[:, :-1] + n[:, 1:])
    eddy = 0.5 * (kzz[:, :-1] + kzz[:, 1:]).unsqueeze(-1)
    # Evaluate D at the face. Averaging cell-centred D biases tenuous layers.
    molecular = _cheng_diffusivity(tf, nf, masses)
    total = eddy + molecular
    log_drop = torch.log(n[:, :-1] / n[:, 1:]).unsqueeze(-1)
    thermal = (temp.diff(dim=1) / tf).unsqueeze(-1)
    drift = (
        (eddy + molecular * ratio) * log_drop + molecular * (1 - ratio) * thermal
    ) / dz[:, None]
    ss = 0.5 * dz[:, None] * drift / total
    up = varying * total * torch.exp(-ss) / dz[:, None]
    down = varying * total * torch.exp(ss) / dz[:, None]

    # One flux per interface, divided by the two different shell volumes.
    r = radius_cm + z
    r_cell = r.clone()
    r_cell[0] += dz[0] / 4
    r_cell[-1] -= dz[-1] / 4
    volume = r_cell.square() * faces.diff()
    area = (radius_cm + faces[1:-1]).square()
    low = (area / volume[:-1])[:, None]
    high = (area / volume[1:])[:, None]
    index = torch.arange(c.numel(), device=c.device).reshape_as(c)
    left, right = index[:, :-1], index[:, 1:]
    diagonal = torch.zeros_like(c)
    diagonal[:, :-1] -= low * up
    diagonal[:, 1:] -= high * down
    flux = torch.zeros_like(c)
    names = {name.upper(): i for i, name in enumerate(ts.species)}
    for entry in boundaries:
        name = entry.species.upper()
        if name not in names:
            name = _normalize_kinetics_base_boundary_species(name)
        if name not in names or not varying[names[name]]:
            continue
        i = names[name]
        for j, sign, kind, value in (
            (0, 1, entry.lower_kind, entry.lower_value),
            (-1, -1, entry.upper_kind, entry.upper_value),
        ):
            # KB prescribed fluxes are per unit planetary surface area,
            # velocities are local. Type 3 uses the limiting D/H velocity.
            if kind == 4:
                flux[:, j, i] += sign * value * radius_cm**2 / volume[j]
            elif kind == 2:
                diagonal[:, j, i] += sign * value * r[j].square() / volume[j]
            elif kind == 3:
                diagonal[:, j, i] -= drift[:, j, i] * radius_cm**2 / volume[j]
            elif kind != 5 or j != 0:
                raise ValueError(f"Unsupported COEFF1 boundary {kind} for {name}")
            # Lower type 5 is imposed by the Titan Dirichlet rows.

    indices = torch.stack(
        [
            torch.cat([index.flatten(), left.flatten(), right.flatten()]),
            torch.cat([index.flatten(), right.flatten(), left.flatten()]),
        ]
    )
    values = torch.cat(
        [diagonal.flatten(), (low * down).flatten(), (high * up).flatten()]
    )
    keep = values != 0
    matrix = SparseSystemMatrix.from_coo(
        indices[:, keep],
        values[keep],
        ncol=state.ncol,
        nlyr=state.nlyr,
        nspecies=state.nspecies,
        dtype=c.dtype,
        device=c.device,
    )
    return TitanCoeff1(matrix, flux)
