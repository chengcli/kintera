#include <gtest/gtest.h>

#include <limits>
#include <torch/torch.h>

#include <kintera/thermo/eval_uhs.hpp>

TEST(PressureDelta, RetainsSubUlpHeating) {
  auto e0 = torch::full({3}, 2.5e7, torch::kFloat32);
  auto gas0 = torch::full_like(e0, 1.e4);
  auto cv0 = torch::full_like(e0, 2.5e4);
  auto de = torch::tensor({0.01f, -0.01f, 0.f});
  auto zero = torch::zeros_like(de);
  ASSERT_TRUE(torch::equal(e0 + de, e0));
  auto dp =
      kintera::eval_const_cv_pressure_delta(e0, gas0, cv0, de, zero, zero);
  EXPECT_EQ(dp.scalar_type(), torch::kFloat32);
  EXPECT_TRUE(torch::allclose(dp, de * 0.4, 2.e-7, 1.e-10));
}

TEST(PressureDelta, CompositionAndEnergyMatchDoubleTotals) {
  auto e0 = torch::full({1}, 2.5e7, torch::kFloat64);
  auto gas0 = torch::full_like(e0, 1.e4);
  auto cv0 = torch::full_like(e0, 2.5e4);
  auto de = torch::tensor({-2.e4, 0., 5.e4}, torch::kFloat64);
  auto dg = torch::tensor({10., -3., 0.}, torch::kFloat64);
  auto dc = torch::tensor({-5., 20., 7.}, torch::kFloat64);
  auto expected = (e0 + de) * (gas0 + dg) / (cv0 + dc) - e0 * gas0 / cv0;
  auto dp = kintera::eval_const_cv_pressure_delta(e0, gas0, cv0, de, dg, dc);
  EXPECT_TRUE(torch::allclose(dp, expected, 1.e-11, 1.e-8));
  auto dp32 = kintera::eval_const_cv_pressure_delta(
      e0.to(torch::kFloat32), gas0.to(torch::kFloat32), cv0.to(torch::kFloat32),
      de.to(torch::kFloat32), dg.to(torch::kFloat32), dc.to(torch::kFloat32));
  EXPECT_TRUE(
      torch::allclose(dp32.to(torch::kFloat64), expected, 2.e-6, 1.e-5));
}

// CANOE-137: the per-species form has no cancelling composition products
TEST(PressureDelta, SpeciesFormIsExactForOneSpecies) {
  // Straka-like rows: rho0 1.16 kg/m3, 5 % / 3 % / 0.1 % / 0 density departures,
  // dthermal 300, -150, 1e-3 (below one FP32 ulp of thermal0 = 2.5e5) and 0
  auto thermal0 = torch::full({4}, 2.5e5, torch::kFloat32);
  auto g = torch::tensor({287.f});
  auto c = torch::tensor({717.5f});
  auto rho0 = torch::full({1, 4}, 1.16f);
  auto drho = torch::tensor({{0.05f, -0.03f, 0.001f, 0.f}});
  auto dthermal = torch::tensor({3.e2f, -1.5e2f, 1.e-3f, 0.f});
  // the sums as the function forms them (one element each, so exact)
  auto cv0 = (rho0 * c.reshape({1, 1})).sum(0);
  auto gas0 = (rho0 * g.reshape({1, 1})).sum(0);
  auto dgas = (drho * g.reshape({1, 1})).sum(0);
  auto dcv = (drho * c.reshape({1, 1})).sum(0);
  auto dp = kintera::eval_const_cv_pressure_delta(thermal0, cv0, dthermal, drho,
                                                  rho0, g, c);
  EXPECT_EQ(dp.scalar_type(), torch::kFloat32);
  // one species: the composition share is exactly zero, the thermal share alone
  EXPECT_TRUE(torch::equal(dp, dthermal * (gas0 + dgas) / (cv0 + dcv)));
  // against the FP64 difference of totals from the FP64 species inputs (the
  // FP32 sums are not exactly consistent, gas0/cv0 != g/c, and would carry a
  // composition term of their own): the species form stays within the
  // departure bound on every row, the summed form misses it on the sub-ulp row
  auto f64 = [](torch::Tensor const& t) { return t.to(torch::kFloat64); };
  auto g64 = f64(g).reshape({1, 1}), c64 = f64(c).reshape({1, 1});
  auto gas0_64 = (f64(rho0) * g64).sum(0), cv0_64 = (f64(rho0) * c64).sum(0);
  auto dgas_64 = (f64(drho) * g64).sum(0), dcv_64 = (f64(drho) * c64).sum(0);
  auto expected = (f64(thermal0) + f64(dthermal)) * (gas0_64 + dgas_64) /
                      (cv0_64 + dcv_64) -
                  f64(thermal0) * gas0_64 / cv0_64;
  auto six = kintera::eval_const_cv_pressure_delta(thermal0, gas0, cv0,
                                                   dthermal, dgas, dcv);
  double eps32 = std::numeric_limits<float>::epsilon();
  auto bound = 8. * eps32 * expected.abs();
  EXPECT_TRUE(((f64(dp) - expected).abs() <= bound).all().item<bool>())
      << dp << expected;
  EXPECT_GT((f64(six) - expected).abs()[2].item<double>(),
            bound[2].item<double>());
}

TEST(PressureDelta, SpeciesFormMatchesDoubleTotalsForAMixture) {
  // dry air and water vapor: the composition term is real and stays at
  // relative round-off in FP32
  auto g = torch::tensor({287., 461.5}, torch::kFloat64);
  auto c = torch::tensor({717.5, 1384.5}, torch::kFloat64);
  auto rho0 = torch::tensor({{1.1, 1.1, 1.1}, {0.01, 0.01, 0.01}},
                            torch::kFloat64);
  auto drho = torch::tensor({{0.05, -0.03, 0.001}, {0.001, -0.0005, 0.0002}},
                            torch::kFloat64);
  auto thermal0 = torch::full({3}, 2.5e5, torch::kFloat64);
  auto dthermal = torch::tensor({3.e2, -1.5e2, 1.e-3}, torch::kFloat64);
  auto gas0 = (rho0 * g.view({2, 1})).sum(0);
  auto cv0 = (rho0 * c.view({2, 1})).sum(0);
  auto dgas = (drho * g.view({2, 1})).sum(0);
  auto dcv = (drho * c.view({2, 1})).sum(0);
  auto expected = (thermal0 + dthermal) * (gas0 + dgas) / (cv0 + dcv) -
                  thermal0 * gas0 / cv0;
  auto dp = kintera::eval_const_cv_pressure_delta(thermal0, cv0, dthermal, drho,
                                                  rho0, g, c);
  EXPECT_TRUE(torch::allclose(dp, expected, 1.e-11, 1.e-9)) << dp << expected;
  auto f32 = [](torch::Tensor const& t) { return t.to(torch::kFloat32); };
  auto dp32 = kintera::eval_const_cv_pressure_delta(
      f32(thermal0), f32(cv0), f32(dthermal), f32(drho), f32(rho0), f32(g),
      f32(c));
  // the two shares each round relatively: the bound is their magnitudes
  auto gv = g.view({2, 1}), cv = c.view({2, 1});
  auto coef = gv * cv.t() - gv.t() * cv;
  auto composition = (drho * torch::tensordot(coef, rho0, {1}, {0})).sum(0);
  auto scale = ((dthermal * (gas0 + dgas)).abs() +
                (thermal0 / cv0 * composition).abs()) /
               (cv0 + dcv);
  double eps32 = std::numeric_limits<float>::epsilon();
  EXPECT_TRUE(((dp32.to(torch::kFloat64) - expected).abs() <= 8. * eps32 * scale)
                  .all()
                  .item<bool>())
      << dp32 << expected;
}
