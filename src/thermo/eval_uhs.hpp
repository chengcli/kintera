#pragma once

// torch
#include <torch/torch.h>

namespace kintera {

// Forward declaration
struct SpeciesThermoImpl;
struct ThermoOptionsImpl;

using SpeciesThermo = std::shared_ptr<SpeciesThermoImpl>;
using ThermoOptions = std::shared_ptr<ThermoOptionsImpl>;

torch::Tensor eval_cv_R(torch::Tensor temp, torch::Tensor conc,
                        SpeciesThermo const& op);

torch::Tensor eval_cp_R(torch::Tensor temp, torch::Tensor conc,
                        SpeciesThermo const& op);

torch::Tensor eval_czh(torch::Tensor temp, torch::Tensor conc,
                       SpeciesThermo const& op);

torch::Tensor eval_czh_ddC(torch::Tensor temp, torch::Tensor conc,
                           SpeciesThermo const& op);

torch::Tensor eval_intEng_R(torch::Tensor temp, torch::Tensor conc,
                            SpeciesThermo const& op);

torch::Tensor eval_enthalpy_R(torch::Tensor temp, torch::Tensor conc,
                              SpeciesThermo const& op);

torch::Tensor eval_entropy_R(torch::Tensor temp, torch::Tensor pres,
                             torch::Tensor conc, torch::Tensor stoich,
                             ThermoOptions const& op);

//! Pressure change of a constant-cv ideal mixture without subtracting totals.
//! thermal0 excludes species energy offsets; gas0 = sum(rho_i R_i) over
//! gas species, cv0 = sum(rho_i cv_i) over all species. Deltas include changes
//! in composition and thermal energy. Inputs broadcast; dtype/device follow
//! ordinary tensor arithmetic. The caller ensures cv0 and cv0 + dcv > 0.
//! This does not implement temperature-dependent heat capacities or nonideal
//! gas corrections; those require their own thermodynamic inversion.
//!
//! The composition share thermal0 dgas - p0 dcv is two products of the
//! reference thermal energy with the departure's gas and heat-capacity shares,
//! each ~ thermal0 drho R/cv and equal for one species: in FP32 each rounds
//! at the totals scale first, so their difference carries ~eps32 R T |drho|
//! of noise wherever drho != 0 (CANOE-134: 5e-4 Pa per cell on a cold
//! bubble, which an HLLC solve turns into spurious contact fluxes). With the
//! summed dgas and dcv that cancellation cannot be avoided; the per-species
//! overload below forms the composition share exactly. Use this form for FP64
//! or where only the sums are known.
inline torch::Tensor eval_const_cv_pressure_delta(torch::Tensor const& thermal0,
                                                  torch::Tensor const& gas0,
                                                  torch::Tensor const& cv0,
                                                  torch::Tensor const& dthermal,
                                                  torch::Tensor const& dgas,
                                                  torch::Tensor const& dcv) {
  auto p0 = thermal0 * gas0 / cv0;
  return (dthermal * (gas0 + dgas) + thermal0 * dgas - p0 * dcv) / (cv0 + dcv);
}

//! The same pressure change from the species departures, without the
//! cancelling products (CANOE-137): the composition share is written as
//!   thermal0 / cv0 * sum_s drho_s sum_t rho0_t (g_s c_t - g_t c_s),
//! whose coefficient matrix is antisymmetric with a zero diagonal, so one
//! species gives exactly zero and a mixture keeps its composition term at
//! relative round-off; the thermal share dthermal (gas0 + dgas) and the
//! denominator cv0 + dcv are as above. drho and rho0 are (nspecies, ...) with
//! the species axis first; rho0, gas_coef = R_s per mass (zero for
//! condensates) and cv_coef = cv_s per mass are cast to drho's dtype and
//! device, so an FP64 reference with FP32 departures is fine; thermal0, cv0
//! and dthermal broadcast over the trailing shape. gas0, dgas and dcv are the
//! sums over species of rho0, drho with the coefficients. The species
//! contraction is an elementwise product summed over the species axis, not a
//! matmul: it has no TF32 path on CUDA.
inline torch::Tensor eval_const_cv_pressure_delta(
    torch::Tensor const& thermal0, torch::Tensor const& cv0,
    torch::Tensor const& dthermal, torch::Tensor const& drho,
    torch::Tensor const& rho0, torch::Tensor const& gas_coef,
    torch::Tensor const& cv_coef) {
  auto ns = drho.size(0);
  TORCH_CHECK(rho0.dim() == drho.dim() && rho0.size(0) == ns &&
                  gas_coef.numel() == ns && cv_coef.numel() == ns,
              "[eval_const_cv_pressure_delta] drho and rho0 need the species "
              "axis first and gas_coef, cv_coef one entry per species");
  std::vector<int64_t> shape(drho.dim(), 1);
  shape[0] = ns;
  auto r0 = rho0.to(drho.options());
  auto g = gas_coef.to(drho.options()).reshape(shape);
  auto c = cv_coef.to(drho.options()).reshape(shape);
  auto gas0 = (r0 * g).sum(0);
  auto dgas = (drho * g).sum(0);
  auto dcv = (drho * c).sum(0);
  // coef[s][t] = g_s c_t - g_t c_s, antisymmetric; coef_rho0[s] = sum_t
  // coef[s][t] rho0[t] as an elementwise product summed over t (no matmul,
  // so no TF32 path on CUDA)
  auto gv = gas_coef.to(drho.options()).reshape({ns, 1});
  auto cv = cv_coef.to(drho.options()).reshape({ns, 1});
  auto coef = gv * cv.t() - gv.t() * cv;  // (ns, ns)
  std::vector<int64_t> cshape(drho.dim() + 1, 1);
  cshape[0] = ns, cshape[1] = ns;
  auto coef_rho0 = (coef.reshape(cshape) * r0.unsqueeze(0)).sum(1);
  auto composition = (drho * coef_rho0).sum(0);
  return (dthermal * (gas0 + dgas) + thermal0 / cv0 * composition) /
         (cv0 + dcv);
}

//! Temperature change of a constant-cv ideal mixture without subtracting
//! totals: T = thermal / cv, so T - T0 = (dthermal - T0 dcv) / (cv0 + dcv) with
//! T0 = thermal0 / cv0. Same conventions as eval_const_cv_pressure_delta; every
//! term is a reference quantity times an increment, so the rounding is relative
//! to the increment (the perturbation form,
//! docs/derivations/perturbation-form.md). Unlike the pressure change above,
//! the two terms are both of the increment's scale (dthermal and T0 dcv are
//! each ~ cv T |drho| / rho, the thermal energy of the departure), so a
//! composition change at constant temperature, where they cancel, leaves only
//! round-off of the departure's own size: there is no totals-scale
//! cancellation to remove here (CANOE-137).
inline torch::Tensor eval_const_cv_temperature_delta(
    torch::Tensor const& thermal0, torch::Tensor const& cv0,
    torch::Tensor const& dthermal, torch::Tensor const& dcv) {
  return (dthermal - thermal0 / cv0 * dcv) / (cv0 + dcv);
}

}  // namespace kintera
