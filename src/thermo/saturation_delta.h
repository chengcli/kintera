#pragma once

// C/C++
#include <cmath>
#include <limits>

// base
#include <configure.h>

namespace kintera {

//! One vapor-cloud pair and its saturation density in departure form:
//!   ln(rho_sat(T_h + tau) / rho_sat(T_h)) = a tau / ((T_h + c)(T_h + tau + c))
//!                                           - g log1p(tau / T_h)
//! ideal (h2o_bryan): a = beta T3, c = 0, g = gamma + 1; antoine: a = B ln 10,
//! c = C, g = 1.
struct SaturationLaw {
  int vapor, cloud;
  double a, c, g;
};

//! rows of the reference tensor (ThermoY::saturation_reference): temperature,
//! heat capacity, S_h = rho_v - rho_sat, rho_sat, vapor, cloud, total density,
//! then the specific internal energy u0 + cv T_h of every species
enum SaturationRow { kTh, kCh, kSh, kRsat, kRvap, kRcld, kRtot, kEh };

/*!
 * \brief Mass condensed at fixed internal energy, from departures only
 *
 * Solves F(delta) = S_h + drho_v - delta - rho_sat,h expm1(D(tau(delta))) = 0
 * by Newton's method, clipped to a bracket (F decreases with delta). No term
 * is the difference of two totals, so in FP32 the rounding is relative to the
 * perturbation (snapy docs/derivations/perturbation-form.md, SNAPy 3.2).
 *
 * \param[out] out    species increments, `so` elements apart
 * \param[in]  drho   density departures, dry air first, `sd` elements apart
 * \param[in]  de     internal energy departure
 * \param[in]  ref    reference rows (SaturationRow), `sr` elements apart
 * \param[in]  cv     specific heat capacities
 * \param[in]  floor  transfers within floor * density return exact zero
 * \return iterations, negative when the solve failed
 */
template <typename T>
DISPATCH_MACRO int saturation_delta(T* out, int64_t so, T const* drho,
                                    int64_t sd, T de, T const* ref, int64_t sr,
                                    T const* cv, int nspecies,
                                    SaturationLaw const& law, T floor) {
  constexpr int max_iter = 40;
  constexpr T eps = std::numeric_limits<T>::epsilon();
  T a = law.a, c = law.c, g = law.g;
  T Th = ref[kTh * sr], rsat = ref[kRsat * sr];

  // thermal energy departure about T_h and total heat capacity
  T heat = de, cap = ref[kCh * sr];
  for (int i = 0; i < nspecies; ++i) {
    out[i * so] = T(0);
    heat -= drho[i * sd] * ref[(kEh + i) * sr];
    cap += drho[i * sd] * cv[i];
  }
  T latent = ref[(kEh + law.vapor) * sr] - ref[(kEh + law.cloud) * sr];
  T dcv = cv[law.cloud] - cv[law.vapor];

  T drv = drho[law.vapor * sd];
  T excess = ref[kSh * sr] + drv;
  // the totals enter only as the limits of the transfer
  T lo = -fmax(T(0), ref[kRcld * sr] + drho[law.cloud * sd]);
  T hi = fmax(T(0), ref[kRvap * sr] + drv);

  T delta = T(0);
  int iter = 0;
  bool converged = false;
  while (!converged && iter++ < max_iter) {
    T cap1 = cap + delta * dcv;
    T tau = (heat + delta * latent) / cap1;
    T T1 = Th + tau;
    T grown = rsat * std::expm1(a * tau / ((Th + c) * (T1 + c)) -
                                g * std::log1p(tau / Th));
    T slope = (rsat + grown) * (a / ((T1 + c) * (T1 + c)) - g / T1);
    T f = excess - delta - grown;
    T df = T(-1) - slope * (latent - tau * dcv) / cap1;
    if (!std::isfinite(f) || !(df < T(0))) {
      delta = std::numeric_limits<T>::quiet_NaN();
      break;
    }
    if (f > T(0))
      lo = delta;
    else
      hi = delta;
    T next = fmax(lo, fmin(hi, delta - f / df));
    if (iter > max_iter / 2) next = lo + (hi - lo) / 2;
    // the round-off of f: its own terms and that of the two terms of tau
    T noise = fabs(excess) + fabs(delta) + fabs(grown) +
              fabs(slope) * (fabs(heat) + fabs(delta * latent)) / cap1;
    converged = fabs(next - delta) <= T(4) * eps * noise;
    delta = next;
  }

  // a solve that did not converge moves nothing and is counted; a NaN is kept
  if (!converged && std::isfinite(delta)) delta = T(0);
  if (!(fabs(delta) <= floor * ref[kRtot * sr])) {
    out[law.vapor * so] = -delta;
    out[law.cloud * so] = delta;
  }
  return converged ? iter : -iter;
}

}  // namespace kintera
