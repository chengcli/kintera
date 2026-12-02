// kintera
#include "kinetics.hpp"

#include <kintera/constants.h>

#include <kintera/thermo/eval_uhs.hpp>
#include <kintera/thermo/nasa9.hpp>

#include "lindemann_falloff.hpp"
#include "sri_falloff.hpp"
#include "three_body.hpp"
#include "troe_falloff.hpp"

namespace kintera {

std::shared_ptr<KineticsImpl> KineticsImpl::create(KineticsOptions const& opts,
                                                   torch::nn::Module* p,
                                                   std::string const& name) {
  TORCH_CHECK(p, "[Kinetics] Parent module is null");
  TORCH_CHECK(opts, "[Kinetics] Options pointer is null");

  return p->register_module(name, Kinetics(opts));
}

KineticsImpl::KineticsImpl(const KineticsOptions& options_)
    : options(options_) {
  TORCH_CHECK(options, "[Kinetics] Options pointer is null");
  populate_thermo(options);
  reset();
}

void KineticsImpl::reset() {
  // a sub-option set to None means no reactions of that type
  if (!options->arrhenius()) options->arrhenius(ArrheniusOptionsImpl::create());
  if (!options->coagulation())
    options->coagulation(CoagulationOptionsImpl::create());
  if (!options->evaporation())
    options->evaporation(EvaporationOptionsImpl::create());
  if (!options->three_body())
    options->three_body(ThreeBodyOptionsImpl::create());
  if (!options->lindemann_falloff())
    options->lindemann_falloff(LindemannFalloffOptionsImpl::create());
  if (!options->troe_falloff())
    options->troe_falloff(TroeFalloffOptionsImpl::create());
  if (!options->sri_falloff())
    options->sri_falloff(SRIFalloffOptionsImpl::create());
  if (!options->kb_falloff())
    options->kb_falloff(KBFalloffOptionsImpl::create());

  auto species = options->species();
  auto nspecies = species.size();

  if (options->verbose()) {
    std::cout << "[Kinetics] initializing with species: "
              << fmt::format("{}", species) << std::endl;
  }

  check_dimensions(options);

  if (!options->offset_zero()) {
    // change internal energy offset to T = 0
    for (int i = 0; i < options->uref_R().size(); ++i) {
      options->uref_R()[i] -= options->cref_R()[i] * options->Tref();
    }

    // change entropy offset to T = 1, P = 1
    for (int i = 0; i < options->vapor_ids().size(); ++i) {
      auto Tref = std::max(options->Tref(), 1.);
      auto Pref = std::max(options->Pref(), 1.);
      options->sref_R()[i] -=
          (options->cref_R()[i] + 1) * log(Tref) - log(Pref);
    }

    // set cloud entropy offset to 0 (not used)
    for (int i = options->vapor_ids().size(); i < options->sref_R().size();
         ++i) {
      options->sref_R()[i] = 0.;
    }
    options->offset_zero(true);
  }

  if (options->verbose()) {
    std::cout << "[Kinetics] species uref_R (K) at T = 0: "
              << fmt::format("{}", options->uref_R()) << std::endl;
    std::cout << "[Kinetics] species sref_R (dimensionless): "
              << fmt::format("{}", options->sref_R()) << std::endl;
  }

  auto reactions = options->reactions();
  n_reactions_orig_ = reactions.size();

  // Detect reversible reactions early for stoich augmentation
  std::vector<int64_t> rev_idx_vec;
  for (int j = 0; j < n_reactions_orig_; ++j) {
    if (reactions[j].reversible()) {
      rev_idx_vec.push_back(j);
    }
  }
  n_reversible_ = rev_idx_vec.size();
  has_reversible_ = n_reversible_ > 0;
  if (has_reversible_) {
    rev_indices_ = torch::tensor(rev_idx_vec, torch::kLong);
  }

  // Build base stoichiometry
  auto stoich_base =
      torch::zeros({(int)nspecies, n_reactions_orig_}, torch::kFloat64);
  for (int j = 0; j < n_reactions_orig_; ++j) {
    auto const& r = reactions[j];
    for (int i = 0; i < (int)species.size(); ++i) {
      auto it = r.reactants().find(species[i]);
      if (it != r.reactants().end()) {
        stoich_base[i][j] = -it->second;
      }
      it = r.products().find(species[i]);
      if (it != r.products().end()) {
        stoich_base[i][j] += it->second;
      }
    }
  }

  // Augment stoich with negated columns for reversible reactions
  if (has_reversible_) {
    auto rev_cols = -stoich_base.index_select(1, rev_indices_);
    stoich = register_buffer("stoich", torch::cat({stoich_base, rev_cols}, 1));
  } else {
    stoich = register_buffer("stoich", stoich_base);
  }

  std::vector<int64_t> ids(options->vapor_ids().begin(),
                           options->vapor_ids().end());
  ids.insert(ids.end(), options->cloud_ids().begin(),
             options->cloud_ids().end());
  for (auto id : ids) {
    TORCH_CHECK(id >= 0 && id < static_cast<int64_t>(species_names.size()),
                "[Kinetics] species id ", id, " is outside the registry of ",
                species_names.size(), " names");
  }
  species_ids = torch::tensor(ids, torch::kInt64);

  if (options->verbose()) {
    std::cout << "[Kinetics] stoichiometry matrix:\n" << stoich << std::endl;
    if (has_reversible_) {
      std::cout << "[Kinetics] augmented with " << n_reversible_
                << " reverse reaction columns" << std::endl;
    }
  }

  // clone() copy-constructs the module, then calls reset() on the copy: both
  // lists start over, or the copy evaluates every family twice
  _nreactions.clear();
  rc_evaluator.clear();

  // register Arrhenius rates
  rc_evaluator.push_back(torch::nn::AnyModule(Arrhenius(options->arrhenius())));
  register_module("arrhenius", rc_evaluator.back().ptr());
  _nreactions.push_back(options->arrhenius()->reactions().size());

  if (options->verbose()) {
    std::cout << "[Kinetics] registered "
              << options->arrhenius()->reactions().size()
              << " Arrhenius reactions" << std::endl;
  }

  // register Coagulation rates
  rc_evaluator.push_back(
      torch::nn::AnyModule(Arrhenius(options->coagulation())));
  register_module("coagulation", rc_evaluator.back().ptr());
  _nreactions.push_back(options->coagulation()->reactions().size());

  if (options->verbose()) {
    std::cout << "[Kinetics] registered "
              << options->coagulation()->reactions().size()
              << " Coagulation reactions" << std::endl;
  }

  // register Evaporation rates
  rc_evaluator.push_back(
      torch::nn::AnyModule(Evaporation(options->evaporation())));
  register_module("evaporation", rc_evaluator.back().ptr());
  _nreactions.push_back(options->evaporation()->reactions().size());

  if (options->verbose()) {
    std::cout << "[Kinetics] registered "
              << options->evaporation()->reactions().size()
              << " Evaporation reactions" << std::endl;
  }

  // register Three-Body rates
  if (options->three_body()->reactions().size() > 0) {
    rc_evaluator.push_back(
        torch::nn::AnyModule(ThreeBody(options->three_body())));
    register_module("three_body", rc_evaluator.back().ptr());
    _nreactions.push_back(options->three_body()->reactions().size());

    if (options->verbose()) {
      std::cout << "[Kinetics] registered "
                << options->three_body()->reactions().size()
                << " Three-Body reactions" << std::endl;
    }
  }

  // register Lindemann Falloff rates
  if (options->lindemann_falloff()->reactions().size() > 0) {
    rc_evaluator.push_back(
        torch::nn::AnyModule(LindemannFalloff(options->lindemann_falloff())));
    register_module("lindemann_falloff", rc_evaluator.back().ptr());
    _nreactions.push_back(options->lindemann_falloff()->reactions().size());

    if (options->verbose()) {
      std::cout << "[Kinetics] registered "
                << options->lindemann_falloff()->reactions().size()
                << " Lindemann Falloff reactions" << std::endl;
    }
  }

  // register Troe Falloff rates
  if (options->troe_falloff()->reactions().size() > 0) {
    rc_evaluator.push_back(
        torch::nn::AnyModule(TroeFalloff(options->troe_falloff())));
    register_module("troe_falloff", rc_evaluator.back().ptr());
    _nreactions.push_back(options->troe_falloff()->reactions().size());

    if (options->verbose()) {
      std::cout << "[Kinetics] registered "
                << options->troe_falloff()->reactions().size()
                << " Troe Falloff reactions" << std::endl;
    }
  }

  // register SRI Falloff rates
  if (options->sri_falloff()->reactions().size() > 0) {
    rc_evaluator.push_back(
        torch::nn::AnyModule(SRIFalloff(options->sri_falloff())));
    register_module("sri_falloff", rc_evaluator.back().ptr());
    _nreactions.push_back(options->sri_falloff()->reactions().size());

    if (options->verbose()) {
      std::cout << "[Kinetics] registered "
                << options->sri_falloff()->reactions().size()
                << " SRI Falloff reactions" << std::endl;
    }
  }

  // register KB Falloff rates
  if (options->kb_falloff() && options->kb_falloff()->reactions().size() > 0) {
    rc_evaluator.push_back(
        torch::nn::AnyModule(KBFalloff(options->kb_falloff())));
    register_module("kb_falloff", rc_evaluator.back().ptr());
    _nreactions.push_back(options->kb_falloff()->reactions().size());

    if (options->verbose()) {
      std::cout << "[Kinetics] registered "
                << options->kb_falloff()->reactions().size()
                << " KB Falloff reactions" << std::endl;
    }
  }

  // --- Build reverse reaction metadata ---
  int nrxn = n_reactions_orig_;

  auto rev_mask_data = torch::zeros({nrxn}, torch::kFloat64);
  auto prod_stoich_data = torch::zeros({(int)nspecies, nrxn}, torch::kFloat64);
  auto react_stoich_data = torch::zeros({(int)nspecies, nrxn}, torch::kFloat64);
  auto dn_data = torch::zeros({nrxn}, torch::kFloat64);

  for (int j = 0; j < nrxn; ++j) {
    auto const& r = reactions[j];
    if (r.reversible()) {
      rev_mask_data[j] = 1.0;
    }
    for (int i = 0; i < (int)species.size(); ++i) {
      auto it = r.products().find(species[i]);
      if (it != r.products().end()) {
        prod_stoich_data[i][j] = it->second;
      }
      it = r.reactants().find(species[i]);
      if (it != r.reactants().end()) {
        react_stoich_data[i][j] = it->second;
      }
    }
    double dn_val = 0.0;
    for (auto const& p : r.products()) dn_val += p.second;
    for (auto const& p : r.reactants()) dn_val -= p.second;
    dn_data[j] = dn_val;
  }

  rev_mask = register_buffer("rev_mask", rev_mask_data);
  prod_stoich = register_buffer("prod_stoich", prod_stoich_data);
  react_stoich = register_buffer("react_stoich", react_stoich_data);
  auto orders = react_stoich_data.clone();
  evaporation_start_ = options->arrhenius()->reactions().size() +
                       options->coagulation()->reactions().size();
  evaporation_count_ = options->evaporation()->reactions().size();
  if (evaporation_count_ > 0) {
    auto ngas = options->vapor_ids().size();
    auto col = orders.narrow(1, evaporation_start_, evaporation_count_);
    col.narrow(0, 0, ngas).zero_();
    auto signed_col =
        stoich_base.narrow(1, evaporation_start_, evaporation_count_);
    auto condensed = signed_col.narrow(0, ngas, nspecies - ngas);
    TORCH_CHECK(
        condensed.lt(0).sum(0).eq(1).all().item<bool>() &&
            (condensed.eq(0) | condensed.eq(-1)).all().item<bool>(),
        "Evaporation requires one condensed reactant with coefficient 1 "
        "and no condensed products");
  }
  forward_orders = register_buffer("forward_orders", orders);
  dn = register_buffer("dn", dn_data);

  if (options->verbose()) {
    int n_rev = rev_mask_data.sum().item<int>();
    std::cout << "[Kinetics] " << n_rev << " reversible reactions out of "
              << nrxn << " total" << std::endl;
  }
}

torch::Tensor KineticsImpl::_equilibrium_constants(torch::Tensor temp,
                                                   torch::Tensor* h_RT) const {
  auto nasa9_coeffs_low = options->nasa9_coeffs_low_tensor(temp.options());
  auto nasa9_coeffs_high = options->nasa9_coeffs_high_tensor(temp.options());
  auto nasa9_Tmid = options->nasa9_Tmid_tensor(temp.options());
  auto g_RT = nasa9_gibbs_RT(temp, nasa9_coeffs_low, nasa9_coeffs_high,
                             nasa9_Tmid, h_RT);
  auto delta_g_RT = torch::matmul(g_RT, stoich.narrow(1, 0, n_reactions_orig_));
  auto log_standconc =
      torch::log(torch::tensor(options->Pref(), temp.options()) /
                 (constants::Rgas * temp));
  return (-delta_g_RT + dn * log_standconc.unsqueeze(-1)).exp();
}

torch::Tensor KineticsImpl::jacobian(
    torch::Tensor temp, torch::Tensor conc, torch::Tensor cvol,
    torch::Tensor rate, torch::Tensor rc_ddC,
    torch::optional<torch::Tensor> rc_ddT,
    torch::optional<torch::Tensor> rate_constants) const {
  // The mass-action rate uses the real, non-negative concentration (#147), so
  // its derivative is formed from the rate constant and the product over the
  // other reactants, k nu_j C_j^(nu_j - 1) prod_{i != j} C_i^nu_i, which is
  // exact at zero concentration, instead of nu_j rate / C_j.
  auto conc_pos = conc.clamp_min(0.);
  auto nspecies = conc.size(-1);
  // A power of the concentration with a finite value and backward at zero.
  // pow(0, e) and its backward are finite for e = 0 and e >= 1, so those keep
  // the plain pow and its gradient (an integer order has a well-defined
  // derivative at zero). For 0 < e < 1 the backward at zero is infinite and
  // for e < 0 the value is, so there the power is taken at a base of 1 where
  // C_j = 0 and at_zero is selected instead; with floor_negative, a negative
  // exponent is also evaluated at C_j floored just above the IEEE 754
  // min-normal.
  double tiny = conc.scalar_type() == torch::kFloat32 ? 1e-30 : 1e-300;
  auto conc_row = conc_pos.unsqueeze(-2);  // (..., 1, nspecies)
  auto present = conc_row.gt(0);
  auto safe_pow = [&](torch::Tensor const& expo, torch::Tensor const& at_zero,
                      bool floor_negative) {
    auto plain = present | expo.ge(1) | expo.eq(0);
    auto base =
        floor_negative
            ? torch::where(expo.lt(0), conc_row.clamp_min(tiny), conc_row)
            : conc_row;
    base = torch::where(plain, base, torch::ones_like(base));
    return torch::where(plain, base.pow(expo), at_zero);
  };
  if (rate_constants.has_value()) {
    TORCH_CHECK(rate_constants->sizes() ==
                    rate.narrow(-1, 0, n_reactions_orig_).sizes(),
                "rate_constants must match the forward reaction rate shape");
  }

  // Build augmented reactant stoichiometry: for forward reactions use
  // react_stoich, for reverse reactions use prod_stoich (products of the
  // original forward reaction become reactants of the reverse).
  torch::Tensor react_st_full;
  if (has_reversible_) {
    auto rev_indices = rev_indices_.to(prod_stoich.device(), torch::kLong);
    auto prod_stoich_rev = prod_stoich.index_select(1, rev_indices);
    react_st_full = torch::cat({forward_orders, prod_stoich_rev}, 1);
  } else {
    react_st_full = forward_orders;
  }
  auto react_st = react_st_full.t();  // (nrxn_aug, nspecies)
  auto concp_fwd = safe_pow(react_st, react_st.eq(0).to(conc.dtype()), false)
                       .prod(-1, /*keepdim=*/true);

  // Assemble the evaporation concentration factors before autograd can save
  // them. Never overwrite a tensor used by a previous multiplication.
  auto reaction_ids = torch::arange(
      react_st.size(0), forward_orders.options().dtype(torch::kLong));
  auto evaporation_rows =
      reaction_ids.ge(evaporation_start_) &
      reaction_ids.lt(evaporation_start_ + evaporation_count_);
  auto ordinary_order = torch::where(evaporation_rows.unsqueeze(-1),
                                     torch::zeros_like(react_st), react_st);

  // Rate constant of every augmented row: the explicit forward constants,
  // with the reverse rows divided by Kc; otherwise rate / prod C^nu where
  // that product is positive. A zero rate carries no rate constant, so
  // without rate_constants the derivative with respect to an absent
  // reactant is 0.
  auto cpow =
      safe_pow(ordinary_order, ordinary_order.eq(0).to(conc.dtype()), false);
  torch::Tensor k;
  if (rate_constants.has_value()) {
    k = rate_constants.value();
    if (has_reversible_ && options->has_nasa9()) {
      auto rev_indices = rev_indices_.to(conc.device(), torch::kLong);
      auto Kc_rev = _equilibrium_constants(temp).index_select(-1, rev_indices);
      k = torch::cat(
          {k, k.index_select(-1, rev_indices) / Kc_rev.clamp_min(1e-250)}, -1);
    }
  } else {
    auto concp = cpow.prod(-1);
    auto positive = concp.gt(0);
    k = torch::where(
        positive, rate / torch::where(positive, concp, torch::ones_like(concp)),
        torch::zeros_like(rate));
  }

  // prod_{i != j} C_i^nu_i without dividing by C_j: the exclusive products
  // from the left and from the right, as running products along the species
  // axis (an innermost-dim cumprod launches one block per short row on CUDA).
  // Out-of-place multiplies, stacked, so the Jacobian stays differentiable.
  auto ones = torch::ones_like(cpow.select(-1, 0));
  std::vector<torch::Tensor> lefts(nspecies), rights(nspecies);
  lefts[0] = ones;
  rights[nspecies - 1] = ones;
  for (int64_t i = 1; i < nspecies; ++i) {
    lefts[i] = lefts[i - 1] * cpow.select(-1, i - 1);
    int64_t r = nspecies - 1 - i;
    rights[r] = rights[r + 1] * cpow.select(-1, r + 1);
  }
  auto left = torch::stack(lefts, -1);
  auto right = torch::stack(rights, -1);
  // nu_j C_j^(nu_j - 1), 0 where the species does not react; the exponent is
  // held at 0 there so that no negative power of a zero concentration forms.
  // A fractional order below 1 has an unbounded derivative at zero
  // concentration: for a negative exponent C_j is floored just above the
  // IEEE 754 min-normal, the finite value the old rate / C_j form gave. The
  // floor is not applied for nu_j >= 1, where the derivative at zero is exact.
  auto expo = torch::where(ordinary_order.ne(0), ordinary_order - 1,
                           torch::zeros_like(ordinary_order));
  // at zero for a fractional order: tiny^(nu_j - 1) below 1, 0 above
  auto at_zero =
      torch::where(expo.lt(0), torch::full_like(expo, tiny).pow(expo),
                   torch::zeros_like(expo));
  auto dpow = ordinary_order * safe_pow(expo, at_zero, true);
  // The concentration factors are multiplied first and k last, as the rate
  // is formed (k times the product): k times nu_j C_j^(nu_j - 1) alone can
  // overflow where the derivative itself is representable.
  auto mass_derivative =
      dpow * left * right * k.unsqueeze(-1) * conc.ge(0).unsqueeze(-2);
  if (evaporation_count_ > 0) {
    auto order =
        forward_orders.narrow(1, evaporation_start_, evaporation_count_).t();
    auto solid = (conc.unsqueeze(-2) * order).sum(-1, true);
    auto cp = solid.clamp_min(0.);
    torch::Tensor k_evap;
    if (rate_constants.has_value()) {
      k_evap =
          rate_constants->narrow(-1, evaporation_start_, evaporation_count_);
    } else {
      TORCH_CHECK(solid.ne(0).all().item<bool>(),
                  "Evaporation at zero solid abundance requires explicit "
                  "rate_constants from forward_with_rate_constants()");
      auto denominator =
          torch::where(solid.gt(0), solid, torch::ones_like(solid));
      k_evap = rate.narrow(-1, evaporation_start_, evaporation_count_) /
               denominator.squeeze(-1);
    }
    auto rows = torch::arange(evaporation_start_,
                              evaporation_start_ + evaporation_count_,
                              forward_orders.options().dtype(torch::kLong));
    concp_fwd = concp_fwd.index_copy(-2, rows, cp);
    mass_derivative = mass_derivative.index_copy(
        -2, rows, k_evap.unsqueeze(-1) * order * solid.ge(0));
  }
  auto jac = concp_fwd * rc_ddC.transpose(-1, -2) + mass_derivative;

  if (rc_ddT.has_value()) {
    auto intEng = eval_intEng_R(temp, conc, options) * constants::Rgas;
    jac -= concp_fwd * rc_ddT.value().unsqueeze(-1) * intEng.unsqueeze(-2) /
           cvol.unsqueeze(-1).unsqueeze(-1);
  }
  return jac;
}

std::tuple<torch::Tensor, torch::Tensor, torch::optional<torch::Tensor>>
KineticsImpl::forward(torch::Tensor temp, torch::Tensor pres,
                      torch::Tensor conc,
                      std::map<std::string, torch::Tensor> const& extra) {
  auto [rate, dc, dt, kf] =
      forward_with_rate_constants(temp, pres, conc, extra);
  return std::make_tuple(rate, dc, dt);
}

void KineticsImpl::to(torch::Device device, torch::Dtype dtype,
                      bool non_blocking) {
  torch::nn::Module::to(device, dtype, non_blocking);
  species_ids = species_ids.to(device, non_blocking);
}

void KineticsImpl::to(torch::Dtype dtype, bool non_blocking) {
  torch::nn::Module::to(dtype, non_blocking);
}

void KineticsImpl::to(torch::Device device, bool non_blocking) {
  torch::nn::Module::to(device, non_blocking);
  species_ids = species_ids.to(device, non_blocking);
}

std::tuple<torch::Tensor, torch::Tensor, torch::optional<torch::Tensor>,
           torch::Tensor>
KineticsImpl::forward_with_rate_constants(
    torch::Tensor temp, torch::Tensor pres, torch::Tensor conc,
    std::map<std::string, torch::Tensor> const& extra) {
  int nrxn_orig = n_reactions_orig_;

  // dimension of reaction rate constants (original reactions only)
  auto vec1 = temp.sizes().vec();
  vec1.push_back(nrxn_orig);
  auto result = torch::empty(vec1, temp.options());

  // dimension of rate constant derivatives (original reactions only)
  auto vec2 = conc.sizes().vec();
  vec2.push_back(nrxn_orig);
  auto rc_ddC = torch::empty(vec2, conc.options());

  // optional temperature derivative
  torch::optional<torch::Tensor> rc_ddT;

  if (options->evolve_temperature()) {
    rc_ddT = torch::empty(vec1, temp.options());
  }

  // Use base stoich (first nrxn_orig columns) for evaluator dispatch
  auto stoich_base = stoich.narrow(1, 0, nrxn_orig);

  std::map<std::string, torch::Tensor> other(extra.begin(), extra.end());
  // the rate modules receive conc expanded over the reactions (below); the
  // third-body ones read this flag rather than guess the layout from shapes,
  // and pick their efficiency columns by these registry ids
  other["conc_expanded"] = torch::ones({1}, torch::kBool);
  // to() moves species_ids with the module; a clone() or reset() rebuilds
  // it on the host, so the use site follows the concentration's device
  other["conc_species"] = species_ids.to(conc.device());
  other["gas_mask"] =
      torch::arange(conc.size(-1), stoich.options())
          .lt(static_cast<int64_t>(options->vapor_ids().size()));
  int first = 0;
  for (int i = 0; i < (int)rc_evaluator.size(); ++i) {
    if (_nreactions[i] == 0) continue;

    other["stoich"] = stoich_base.narrow(1, first, _nreactions[i]);

    torch::Tensor rate;

    vec2.back() = _nreactions[i];
    auto conc1 = conc.unsqueeze(-1).expand(vec2).clone();
    conc1.requires_grad_(true);

    if (options->evolve_temperature()) {
      vec1.back() = _nreactions[i];
      auto temp1 = temp.unsqueeze(-1).expand(vec1);
      temp1.requires_grad_(true);

      rate = rc_evaluator[i].forward(temp1, pres, conc1, other);
      rate.backward(torch::ones_like(rate));

      if (conc1.grad().defined()) {
        rc_ddC.narrow(-1, first, _nreactions[i]) = conc1.grad();
      } else {
        rc_ddC.narrow(-1, first, _nreactions[i]).fill_(0.);
      }

      if (temp1.grad().defined()) {
        rc_ddT.value().narrow(-1, first, _nreactions[i]) = temp1.grad();
      } else {
        rc_ddT.value().narrow(-1, first, _nreactions[i]).fill_(0.);
      }
    } else {
      rate = rc_evaluator[i].forward(temp, pres, conc1, other);

      if (rate.requires_grad()) {
        rate.backward(torch::ones_like(rate));
      }

      if (conc1.grad().defined()) {
        rc_ddC.narrow(-1, first, _nreactions[i]) = conc1.grad();
      } else {
        rc_ddC.narrow(-1, first, _nreactions[i]).fill_(0.);
      }
    }

    result.narrow(-1, first, _nreactions[i]) = rate;
    first += _nreactions[i];
  }

  // Optional external rate-constant override for selected reactions. A tensor
  // `extra["kf_override"]` of shape (..., nreaction_orig) whose FINITE entries
  // replace the computed rate constant (use NaN where no override applies).
  // The overridden reactions' rate-constant derivative rc_ddC is zeroed: the
  // supplied value is treated as constant in concentration, so the mass-action
  // and Jacobian are still assembled by the core engine while a caller injects
  // bespoke rates (e.g. KB UPDATE_CHEMB). Forward-only (irreversible) use.
  {
    auto it = extra.find("kf_override");
    if (it != extra.end() && it->second.numel() > 0) {
      auto ovr = it->second.to(result.dtype());
      auto ovr_mask = torch::isfinite(ovr);
      result = torch::where(ovr_mask, ovr, result);
      rc_ddC = torch::where(ovr_mask.unsqueeze(-2), torch::zeros_like(rc_ddC),
                            rc_ddC);
    }
  }

  // Mass action with the real, non-negative concentration: an absent
  // reactant gives an exact zero rate (#147). jacobian() forms the
  // derivative from the rate constants, so no floor is needed to carry k
  // through the rate at zero concentration.
  auto conc_pos = conc.clamp_min(0.);

  // mass-action forward: k_f * product(C_reactant^stoich)
  auto rate_f = result * conc_pos.unsqueeze(-1).pow(forward_orders).prod(-2);
  if (evaporation_count_ > 0) {
    auto orders =
        forward_orders.narrow(1, evaporation_start_, evaporation_count_);
    auto cp = (conc.unsqueeze(-1) * orders).sum(-2).clamp_min(0.);
    rate_f.narrow(-1, evaporation_start_, evaporation_count_)
        .copy_(result.narrow(-1, evaporation_start_, evaporation_count_) * cp);
  }

  // Split forward/reverse: augment rates with separate reverse entries
  if (has_reversible_ && options->has_nasa9()) {
    auto rev_indices = rev_indices_.to(result.device(), torch::kLong);
    torch::Tensor h_RT;
    auto Kc = _equilibrium_constants(temp, &h_RT);

    // Extract only reversible reactions
    auto Kc_rev = Kc.index_select(-1, rev_indices);
    auto kf_rev = result.index_select(-1, rev_indices);
    auto prod_stoich_rev = prod_stoich.index_select(1, rev_indices);
    auto conc_prod_rev = conc_pos.unsqueeze(-1).pow(prod_stoich_rev).prod(-2);

    // Reverse rate = (k_f / Kc) * product(C_product^stoich), no clamp
    auto kr_rev = kf_rev / Kc_rev.clamp_min(1e-250);
    auto rate_rev = kr_rev * conc_prod_rev;

    // Augment rates: [forward_all, reverse_reversible]
    rate_f = torch::cat({rate_f, rate_rev}, -1);

    // Augment rc_ddC: reverse rate constant derivative = d(k_f)/d[C] / Kc
    auto rc_ddC_fwd_rev = rc_ddC.index_select(-1, rev_indices);
    auto rc_ddC_rev = rc_ddC_fwd_rev / Kc_rev.clamp_min(1e-250).unsqueeze(-2);
    rc_ddC = torch::cat({rc_ddC, rc_ddC_rev}, -1);

    // dk_r/dT = (dk_f/dT)/Kc - k_r dlnKc/dT; Kc held where its clamp is active
    if (rc_ddT.has_value()) {
      auto dlnKc =
          ((torch::matmul(h_RT, stoich_base) - dn) / temp.unsqueeze(-1))
              .index_select(-1, rev_indices);
      auto rc_ddT_rev = rc_ddT.value().index_select(-1, rev_indices) /
                            Kc_rev.clamp_min(1e-250) -
                        kr_rev * torch::where(Kc_rev > 1e-250, dlnKc,
                                              torch::zeros_like(dlnKc));
      rc_ddT = torch::cat({rc_ddT.value(), rc_ddT_rev}, -1);
    }
  }

  return std::make_tuple(rate_f.detach(), rc_ddC, rc_ddT, result.detach());
}

}  // namespace kintera
