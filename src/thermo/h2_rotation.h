#pragma once

#include <configure.h>

#include <cmath>

namespace kintera {

constexpr double kNasa9Tref = 300.0;      // matches ThermoOptions default Tref
constexpr double kHcOverK = 1.438776877;  // cm K, second radiation constant
constexpr int kJmax = 40;

// E(J)/k [K] of H2 X, v = 0, relative to J = 0: the measured X(J) of
// Salumbides et al. 2011 (arXiv:1107.3802) Table II for J <= 16 (not its
// separate relativistic/QED column); above, B0 x - D0 x^2 + H0 x^3, x =
// J(J+1), a least-squares fit to that table (max |fit - table| 1.50 cm^-1 =
// 2.16 K, at J = 15). The table alone sets cp/R to 1e-6 below 1000 K; the
// fitted J > 16 levels add > 1e-4 above 1350 K and > 1e-2 above 2130 K, and
// are extrapolated to kJmax there (no vibration, no dissociation).
DISPATCH_MACRO inline double h2_level_K(int J) {
  double const X[17] = {0.,        118.48684, 354.3733, 705.5189, 1168.7982,
                        1740.1895, 2414.898,  3187.472, 4051.943, 5001.963,
                        6030.921,  7132.066,  8298.600, 9523.794, 10801.008,
                        12123.83,  13485.99};
  double x = J * (J + 1.);
  return kHcOverK * (J <= 16
                         ? X[J]
                         : x * (5.9222792414e+01 -
                                x * (4.2868152019e-02 - x * 2.7348350299e-05)));
}

// H2 rotation (measured levels, J = 0..kJmax) for use-h2-cp, per cell on
// CPU/CUDA: <E/k>, cv_rot/R and s_rot/R = ln Z + <E/k>/T; eq 0 para:ortho
// fp:1-fp (normal 1:3), 1 equil.
DISPATCH_MACRO inline void h2_rot(double T, int eq, double* m1, double* cv,
                                  double* s, double fp = 0.25) {
  double z[2] = {}, s1[2] = {}, s2[2] = {};
  for (int J = 0; J <= kJmax; ++J) {
    int k = eq ? 0 : J % 2;  // normal: para (even J) and ortho apart
    double m = h2_level_K(J);
    double w = (2. * J + 1.) * (eq && J % 2 ? 3. : 1.) * exp(-m / T);
    z[k] += w;
    s1[k] += w * m;
    s2[k] += w * m * m;
  }
  *m1 = *cv = *s = 0.;
  for (int k = 0; k < 2 - eq; ++k) {
    double f = eq ? 1. : (k ? 1. - fp : fp), a = s1[k] / z[k];
    *m1 += f * a;
    *cv += f * ((s2[k] / z[k] - a * a) / (T * T));
    *s += f * (log(z[k]) + a / T);
  }
}

// equilibrium para fraction f_eq(T) = z_p / (z_p + 3 z_o)
DISPATCH_MACRO inline double h2_para_eq(double T) {
  double z[2] = {};
  for (int J = 0; J <= kJmax; ++J)
    z[J % 2] += (2. * J + 1.) * exp(-h2_level_K(J) / T);
  return z[0] / (z[0] + 3. * z[1]);
}

// 0 e/R, 1 cv/R, 2 s/R of H2; e and s are relative to kNasa9Tref
DISPATCH_MACRO inline double h2_rot_eval(double T, int eq, int what,
                                         double fp = 0.25) {
  double m, cv, s, m0, cv0, s0;
  h2_rot(T, eq, &m, &cv, &s, fp);
  h2_rot(kNasa9Tref, eq, &m0, &cv0, &s0, fp);
  if (what == 1) return 1.5 + cv;
  if (what == 2) return 2.5 * log(T / kNasa9Tref) + (s - s0);
  return 1.5 * (T - kNasa9Tref) + (m - m0);
}
DISPATCH_MACRO inline double h2_rot_normal(double T, double) {
  return h2_rot_eval(T, 0, 0);
}
DISPATCH_MACRO inline double h2_rot_normal_ddT(double T, double) {
  return h2_rot_eval(T, 0, 1);
}
DISPATCH_MACRO inline double h2_rot_normal_s(double T, double) {
  return h2_rot_eval(T, 0, 2);
}
DISPATCH_MACRO inline double h2_rot_equilibrium(double T, double) {
  return h2_rot_eval(T, 1, 0);
}
DISPATCH_MACRO inline double h2_rot_equilibrium_ddT(double T, double) {
  return h2_rot_eval(T, 1, 1);
}
DISPATCH_MACRO inline double h2_rot_equilibrium_s(double T, double) {
  return h2_rot_eval(T, 1, 2);
}

// frozen: para fraction held at f = f_eq(T), each spin ensemble equilibrated,
// no ortho-para conversion heat. A heat-capacity-only mode: e, s and every
// path built on them (VU->T, UV, adiabat) refuse it (eval_uhs.cpp); the e and
// s kernels below only fill the tables, and their values are never returned.
DISPATCH_MACRO inline double h2_rot_frozen(double T, double) {
  return h2_rot_eval(T, 0, 0, h2_para_eq(T));
}
DISPATCH_MACRO inline double h2_rot_frozen_ddT(double T, double) {
  return h2_rot_eval(T, 0, 1, h2_para_eq(T));
}
DISPATCH_MACRO inline double h2_rot_frozen_s(double T, double) {
  return h2_rot_eval(T, 0, 2, h2_para_eq(T));
}

// cp/R of the pure para (even J) and ortho (odd J) ensembles:
// frozen cp = f_eq(T) cp_para + (1 - f_eq(T)) cp_ortho
inline double h2_cp_para(double T) { return 1. + h2_rot_eval(T, 0, 1, 1.); }
inline double h2_cp_ortho(double T) { return 1. + h2_rot_eval(T, 0, 1, 0.); }

}  // namespace kintera
