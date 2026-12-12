#pragma once

#include <configure.h>

#include <cmath>

namespace kintera {

constexpr double kNasa9Tref = 300.0;  // matches ThermoOptions default Tref
constexpr double kThetaRot = 87.55;   // K, H2 rotational temperature
constexpr int kJmax = 40;

// Rigid-rotor H2 (theta_rot, J = 0..kJmax) for use-h2-cp, per cell on CPU/CUDA:
// <m>, cv_rot/R and s_rot/R = ln Z + theta <m>/T; eq 0 para:ortho fp:1-fp
// (normal 1:3), 1 equil.
DISPATCH_MACRO inline void h2_rot(double T, int eq, double* m1, double* cv,
                                  double* s, double fp = 0.25) {
  double z[2] = {}, s1[2] = {}, s2[2] = {};
  for (int J = 0; J <= kJmax; ++J) {
    int k = eq ? 0 : J % 2;  // normal: para (even J) and ortho apart
    double m = J * (J + 1.);
    double w =
        (2. * J + 1.) * (eq && J % 2 ? 3. : 1.) * exp(-kThetaRot * m / T);
    z[k] += w;
    s1[k] += w * m;
    s2[k] += w * m * m;
  }
  *m1 = *cv = *s = 0.;
  for (int k = 0; k < 2 - eq; ++k) {
    double f = eq ? 1. : (k ? 1. - fp : fp), a = s1[k] / z[k];
    *m1 += f * a;
    *cv += f * ((kThetaRot / T) * (kThetaRot / T) * (s2[k] / z[k] - a * a));
    *s += f * (log(z[k]) + kThetaRot * a / T);
  }
}

// equilibrium para fraction f_eq(T) = z_p / (z_p + 3 z_o)
DISPATCH_MACRO inline double h2_para_eq(double T) {
  double z[2] = {};
  for (int J = 0; J <= kJmax; ++J)
    z[J % 2] += (2. * J + 1.) * exp(-kThetaRot * J * (J + 1.) / T);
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
  return 1.5 * (T - kNasa9Tref) + kThetaRot * (m - m0);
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
