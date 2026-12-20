from __future__ import annotations

import torch

from .chemistry import build_chemistry_jacobian, build_photochemistry_jacobian
from .matrix import SparseSystemMatrix, add_sparse_system_matrices
from .source import (
    LocalSourceLinearization,
    LocalSourceTerm,
    build_source_global_operator,
    build_source_linearization,
)
from .atm_state2d import AtmState2D, SpeciesBoundaryConditions2D
from .transport import build_transport_matrix


def build_implicit_operator(
    state: AtmState2D,
    kzz: torch.Tensor,
    *,
    kyy: torch.Tensor | None = None,
    kzy: torch.Tensor | None = None,
    kyz: torch.Tensor | None = None,
    binary_diffusion: torch.Tensor | None = None,
    molecular_weights: torch.Tensor | None = None,
    species_diffusion_scale: torch.Tensor | None = None,
    density: torch.Tensor | None = None,
    transport_form: str | None = None,
    include_gravity: bool = True,
    kinetics=None,
    photo_chem=None,
    actinic_flux: torch.Tensor | None = None,
    source_terms: list[LocalSourceTerm] | None = None,
    include_identity: bool = False,
    dt: float | None = None,
    boundary_conditions: SpeciesBoundaryConditions2D | None = None,
    charge_balance_indices: "tuple[list[int], int] | None" = None,
    source_linearization: LocalSourceLinearization | None = None,
    global_source_operator: SparseSystemMatrix | None = None,
    _source_operator_computed: bool = False,
) -> SparseSystemMatrix:
    """Assemble the full implicit operator for transport and chemistry.

    The returned matrix acts on the flattened species state. Transport terms
    come from ``build_transport_matrix``. Chemistry and photochemistry
    contribute cell-local Jacobian blocks on the diagonal. When
    ``include_identity`` is enabled, ``I / dt`` is also added to the diagonal
    for backward-Euler style steady-state or implicit time-marching solves.

    ``source_linearization`` / ``global_source_operator`` let a caller that has
    already linearized ``source_terms`` around this exact state hand the result
    in rather than have it recomputed here. ``build_implicit_step_system``
    needs the linearization for the right-hand side and used to compute it a
    second time through this function -- on a Mars column that is the full
    chemistry plus 2610-wavelength photolysis Jacobian (60 ms) evaluated twice
    per Newton iteration. Pass ``_source_operator_computed=True`` to declare
    that ``global_source_operator`` is authoritative even when it is ``None``
    (the common case: most source terms contribute no global operator).
    """
    operator = build_transport_matrix(
        state,
        kzz,
        kyy=kyy,
        kzy=kzy,
        kyz=kyz,
        binary_diffusion=binary_diffusion,
        include_gravity=include_gravity,
        molecular_weights=molecular_weights,
        species_diffusion_scale=species_diffusion_scale,
        density=density,
        form=transport_form,
        boundary_conditions=None,
    )

    diag_update = torch.zeros(
        (state.ncol, state.nlyr, state.nspecies, state.nspecies),
        dtype=state.dtype,
        device=state.device,
    )
    if kinetics is not None:
        diag_update = diag_update + build_chemistry_jacobian(
            kinetics, state.temperature, state.pressure, state.concentration
        )
    if photo_chem is not None:
        if actinic_flux is None:
            raise ValueError("actinic_flux is required when photo_chem is provided")
        diag_update = diag_update + build_photochemistry_jacobian(
            photo_chem, state.temperature, state.concentration, actinic_flux
        )
    if source_terms is not None:
        if source_linearization is None:
            source_linearization = build_source_linearization(
                state, source_terms,
                charge_balance_indices=charge_balance_indices,
            )
        diag_update = diag_update + source_linearization.jacobian

    if include_identity:
        if dt is None:
            raise ValueError("dt is required when include_identity is True")
        eye = torch.eye(state.nspecies, dtype=state.dtype, device=state.device)
        diag_update = diag_update + eye.view(1, 1, state.nspecies, state.nspecies) / dt

    matrix = operator.add_diagonal(diag_update)
    if source_terms is not None:
        if not _source_operator_computed:
            global_source_operator = build_source_global_operator(state, source_terms)
        if global_source_operator is not None:
            matrix = add_sparse_system_matrices(matrix, global_source_operator)
    if boundary_conditions is None:
        return matrix

    from .transport import _apply_boundary_conditions

    return _apply_boundary_conditions(state, matrix, boundary_conditions)


def build_implicit_step_system(
    state: AtmState2D,
    kzz: torch.Tensor,
    dt: float,
    *,
    kyy: torch.Tensor | None = None,
    kzy: torch.Tensor | None = None,
    kyz: torch.Tensor | None = None,
    binary_diffusion: torch.Tensor | None = None,
    molecular_weights: torch.Tensor | None = None,
    species_diffusion_scale: torch.Tensor | None = None,
    density: torch.Tensor | None = None,
    transport_form: str | None = None,
    include_gravity: bool = True,
    source_terms: list[LocalSourceTerm] | None = None,
    c0: torch.Tensor | None = None,
    charge_balance_indices: "tuple[list[int], int] | None" = None,
) -> tuple[SparseSystemMatrix, torch.Tensor]:
    """Build a backward-Euler system with linearized local source terms.

    Source terms are linearized around ``state.concentration`` as
    ``S(c_new) ~= S(c_k) + J(c_k) * (c_new - c_k)`` where ``c_k`` is taken from
    ``state.concentration``. The returned system solves
    ``(I - dt * (T + J(c_k))) c_new = c0 + dt * (S(c_k) - J(c_k) c_k)``.

    When ``c0`` is omitted the RHS uses ``state.concentration`` itself as the
    backward-Euler starting point — this is the original single-shot frozen
    linearization. Pass ``c0`` explicitly to keep the BE starting point fixed
    across Newton iterations that re-linearize at successive ``c_k``.
    """

    source_linearization = None
    global_source_operator = None
    if source_terms is not None:
        source_linearization = build_source_linearization(
            state, source_terms,
            charge_balance_indices=charge_balance_indices,
        )
        global_source_operator = build_source_global_operator(state, source_terms)
    operator = build_implicit_operator(
        state,
        kzz,
        kyy=kyy,
        kzy=kzy,
        kyz=kyz,
        binary_diffusion=binary_diffusion,
        include_gravity=include_gravity,
        molecular_weights=molecular_weights,
        species_diffusion_scale=species_diffusion_scale,
        density=density,
        transport_form=transport_form,
        source_terms=source_terms,
        charge_balance_indices=charge_balance_indices,
        # Both were just built above, around this same state -- reuse them
        # instead of paying for the chemistry/photolysis Jacobian twice.
        source_linearization=source_linearization,
        global_source_operator=global_source_operator,
        _source_operator_computed=True,
    )
    # Conditional matrix scaling for numerical conditioning.
    #
    # The natural BE system is ``(I - dt*L) c_new = c0 + dt*(S - L*c_k)``
    # where ``L = T + J(c_k)``. This form is well-conditioned at small dt
    # (A ≈ I) but at large dt (e.g. dt = 1e+9, |L| ≈ 4e+6) the matrix entries
    # reach 4e+15 and we lose ~13 digits of precision when solving.
    #
    # The 1/dt-scaled form ``(I/dt - L) c_new = c0/dt + (S - L*c_k)`` is
    # well-conditioned at large dt (entries ~ |L|) but at small dt (e.g.
    # dt = 1e-15) the diagonal 1/dt = 1e+15 swamps everything and tiny
    # rounding errors make Newton reject. So we use:
    #   - natural form when dt < ``RESCALE_THRESHOLD`` (default 1 s)
    #   - rescaled form when dt >= threshold
    # Threshold is the geometric mean of dt at which the two forms have
    # comparable conditioning, ~1 / sqrt(|L|^2). For |L|~4e+6 that's ~5e-4 s;
    # 1 s is a safe round number on the rescaled side.
    _RESCALE_THRESHOLD = 1.0
    if float(dt) >= _RESCALE_THRESHOLD:
        dt_inv = 1.0 / float(dt)
        system = operator.affine_with_identity(-1.0, dt_inv)
        rhs_c = state.concentration if c0 is None else c0
        rhs = dt_inv * rhs_c
        if source_linearization is not None:
            jacobian_state = torch.einsum(
                "clij,clj->cli",
                source_linearization.jacobian,
                state.concentration,
            )
            if global_source_operator is not None:
                jacobian_state = jacobian_state + global_source_operator.matvec(
                    state.concentration
                )
            rhs = rhs + (source_linearization.tendency - jacobian_state)
    else:
        system = operator.affine_with_identity(-float(dt), 1.0)
        rhs = state.concentration if c0 is None else c0
        if source_linearization is not None:
            jacobian_state = torch.einsum(
                "clij,clj->cli",
                source_linearization.jacobian,
                state.concentration,
            )
            if global_source_operator is not None:
                jacobian_state = jacobian_state + global_source_operator.matvec(
                    state.concentration
                )
            rhs = rhs + float(dt) * (source_linearization.tendency - jacobian_state)
    return system, rhs
