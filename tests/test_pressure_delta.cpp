#include <gtest/gtest.h>
#include <torch/torch.h>

#include <kintera/thermo/eval_uhs.hpp>
#include <limits>
#include <vector>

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

// CANOE-137: the per-species form has no cancelling composition products.
// One test, two rows as parameters: one species (the composition share is
// exactly zero) and a dry-air + water-vapor mixture (a real composition term
// at relative round-off); each row against the FP64 difference of totals from
// the FP64 species inputs
struct SpeciesRow {
  char const* name;
  std::vector<double> g, c;                     // per species
  std::vector<std::vector<double>> rho0, drho;  // (species, cells)
  std::vector<double> thermal0, dthermal;       // (cells)
};

class PressureDeltaSpeciesForm : public ::testing::TestWithParam<SpeciesRow> {};

TEST_P(PressureDeltaSpeciesForm, MatchesDoubleTotalsAtRelativeRoundOff) {
  auto const& r = GetParam();
  auto vec = [](std::vector<double> const& v) {
    return torch::tensor(v, torch::kFloat64);
  };
  auto mat = [&](std::vector<std::vector<double>> const& m) {
    std::vector<torch::Tensor> rows;
    for (auto const& v : m) rows.push_back(vec(v));
    return torch::stack(rows);
  };
  auto g = vec(r.g), c = vec(r.c), rho0 = mat(r.rho0), drho = mat(r.drho);
  auto thermal0 = vec(r.thermal0), dthermal = vec(r.dthermal);
  int64_t ns = g.numel();
  auto gv = g.reshape({ns, 1}), cv = c.reshape({ns, 1});
  auto gas0 = (rho0 * gv).sum(0), cv0 = (rho0 * cv).sum(0);
  auto dgas = (drho * gv).sum(0), dcv = (drho * cv).sum(0);
  auto expected = (thermal0 + dthermal) * (gas0 + dgas) / (cv0 + dcv) -
                  thermal0 * gas0 / cv0;
  // FP64: the exact algebra
  auto dp = kintera::eval_const_cv_pressure_delta(thermal0, cv0, dthermal, drho,
                                                  rho0, g, c);
  EXPECT_TRUE(torch::allclose(dp, expected, 1.e-11, 1.e-9)) << r.name;
  // FP32 on FP32 inputs: within 8 eps32 of the two shares' magnitudes (one
  // species: the thermal share alone, so 8 eps32 |dp|)
  auto f32 = [](torch::Tensor const& t) { return t.to(torch::kFloat32); };
  auto cv0_32 = (f32(rho0) * f32(c).reshape({ns, 1})).sum(0);
  auto dp32 = kintera::eval_const_cv_pressure_delta(f32(thermal0), cv0_32,
                                                    f32(dthermal), f32(drho),
                                                    f32(rho0), f32(g), f32(c));
  EXPECT_EQ(dp32.scalar_type(), torch::kFloat32);
  auto coef = gv * cv.t() - gv.t() * cv;
  auto composition = (drho * torch::tensordot(coef, rho0, {1}, {0})).sum(0);
  auto scale = ((dthermal * (gas0 + dgas)).abs() +
                (thermal0 / cv0 * composition).abs()) /
               (cv0 + dcv);
  double eps32 = std::numeric_limits<float>::epsilon();
  EXPECT_TRUE(
      ((dp32.to(torch::kFloat64) - expected).abs() <= 8. * eps32 * scale)
          .all()
          .item<bool>())
      << r.name << " " << dp32 << expected;
  // an FP64 reference with FP32 departures: rho0 is cast like the coefficients
  auto dp32_mixed = kintera::eval_const_cv_pressure_delta(
      f32(thermal0), cv0_32, f32(dthermal), f32(drho), rho0, g, c);
  EXPECT_TRUE(torch::equal(dp32_mixed, dp32)) << r.name;
  // the same rows on CUDA when a device is present: bitwise with the CPU
  if (torch::cuda::is_available()) {
    auto cu = [](torch::Tensor const& t) { return t.to(torch::kCUDA); };
    auto dp_cuda = kintera::eval_const_cv_pressure_delta(
        cu(thermal0), cu(cv0), cu(dthermal), cu(drho), cu(rho0), cu(g), cu(c));
    EXPECT_TRUE(torch::equal(dp_cuda.cpu(), dp)) << r.name;
    auto dp32_cuda = kintera::eval_const_cv_pressure_delta(
        cu(f32(thermal0)), cu(cv0_32), cu(f32(dthermal)), cu(f32(drho)),
        cu(f32(rho0)), cu(f32(g)), cu(f32(c)));
    EXPECT_TRUE(torch::equal(dp32_cuda.cpu(), dp32)) << r.name;
  }
  if (ns == 1) {
    // one species: the composition share is exactly zero, so the FP32 result
    // is the thermal share bitwise, as the function forms it
    auto gas0_32 = (f32(rho0) * f32(g).reshape({ns, 1})).sum(0);
    auto dgas_32 = (f32(drho) * f32(g).reshape({ns, 1})).sum(0);
    auto dcv_32 = (f32(drho) * f32(c).reshape({ns, 1})).sum(0);
    EXPECT_TRUE(torch::equal(
        dp32, f32(dthermal) * (gas0_32 + dgas_32) / (cv0_32 + dcv_32)))
        << r.name;
  }
}

INSTANTIATE_TEST_SUITE_P(
    Rows, PressureDeltaSpeciesForm,
    ::testing::Values(
        // Straka-like dry air: rho0 1.16 kg/m3; 5 %, -3 %, 0.1 % and 0 density
        // departures; dthermal 300, -150, 1e-3 (below one FP32 ulp of
        // thermal0 = 2.5e5) and 0
        SpeciesRow{"one_species",
                   {287.},
                   {717.5},
                   {{1.16, 1.16, 1.16, 1.16}},
                   {{0.05, -0.03, 0.001, 0.}},
                   {2.5e5, 2.5e5, 2.5e5, 2.5e5},
                   {3.e2, -1.5e2, 1.e-3, 0.}},
        // dry air and water vapor
        SpeciesRow{"mixture",
                   {287., 461.5},
                   {717.5, 1384.5},
                   {{1.1, 1.1, 1.1}, {0.01, 0.01, 0.01}},
                   {{0.05, -0.03, 0.001}, {0.001, -0.0005, 0.0002}},
                   {2.5e5, 2.5e5, 2.5e5},
                   {3.e2, -1.5e2, 1.e-3}}),
    [](::testing::TestParamInfo<SpeciesRow> const& info) {
      return info.param.name;
    });
