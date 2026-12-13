#pragma once

// C/C++
#include <array>
#include <string>
#include <vector>

// c10
#include <c10/core/TensorOptions.h>

// kintera
#include <kintera/utils/user_funcs.hpp>

// arg
#include "add_arg.h"

namespace at {
class Tensor;
}  // namespace at

namespace YAML {
class Node;
}  // namespace YAML

namespace kintera {

using Nasa9CoeffArray = std::array<double, 9>;
using Nasa9CoeffTable = std::vector<Nasa9CoeffArray>;

void init_species_from_yaml(std::string filename);
void init_species_from_yaml(YAML::Node const& config);
//! Initialize species and thermo data from a KINETICS-base master input file.
void init_species_from_kinetics_base(std::string const& master_input_path);
//! Empty the registry; the next card loaded refills it.
void clear_species_registry();
void ensure_species_initialized(std::string const& filename);
void ensure_species_initialized(YAML::Node const& config);
//! Reject unknown keys in the `reference-state` block, suggesting the closest.
void check_reference_state(YAML::Node const& config);

//! Evaluate standard-state Gibbs energy g/RT from the bundled NASA-9 database.
at::Tensor nasa9_gibbs_rt(at::Tensor temp,
                          std::vector<std::string> const& species);

struct SpeciesThermoImpl {
  static std::shared_ptr<SpeciesThermoImpl> create() {
    return std::make_shared<SpeciesThermoImpl>();
  }

  virtual ~SpeciesThermoImpl() = default;

  //! \return species names
  std::vector<std::string> species() const;

  at::Tensor narrow_copy(at::Tensor data,
                         std::shared_ptr<SpeciesThermoImpl> const& other) const;
  void accumulate(at::Tensor& data, at::Tensor const& other_data,
                  std::shared_ptr<SpeciesThermoImpl> const& other) const;
  bool has_nasa9() const;
  at::Tensor nasa9_coeffs_low_tensor(
      c10::TensorOptions const& options = c10::TensorOptions()) const;
  at::Tensor nasa9_coeffs_high_tensor(
      c10::TensorOptions const& options = c10::TensorOptions()) const;
  at::Tensor nasa9_Tmid_tensor(
      c10::TensorOptions const& options = c10::TensorOptions()) const;

  ADD_ARG(std::vector<int>, vapor_ids);
  ADD_ARG(std::vector<int>, cloud_ids);

  ADD_ARG(std::vector<double>, cref_R);
  ADD_ARG(std::vector<double>, uref_R);
  ADD_ARG(std::vector<double>, sref_R);

  //! species names and molar masses [kg/mol], copied from the registry when
  //! the object is built, so that a card loaded later cannot change them
  ADD_ARG(std::vector<std::string>, names);
  ADD_ARG(std::vector<double>, mu);

  ADD_ARG(std::vector<std::string>, intEng_R_extra);
  ADD_ARG(std::vector<std::string>, cp_R_extra);

  //! only used for gas species, the rests are no-ops
  ADD_ARG(std::vector<std::string>, entropy_R_extra);

  //! This variable is funny. Because compressibility factor only applies to
  //! gas and we need extra enthalpy functions for cloud species, so we combined
  //! compressibility factor and extra enthalpy functions into one variable
  //! called czh, which has the size of nspcies
  ADD_ARG(std::vector<std::string>, czh);

  //! Similarly, the derivative of compressibility factor with respect to
  //! concentration is stored here, with first 'ngas' entries being
  //! valid numbers. The rests are no-ops.
  ADD_ARG(std::vector<std::string>, czh_ddC);

  //! NASA-9 low-temperature coefficients, one 9-coefficient record per species.
  ADD_ARG(Nasa9CoeffTable, nasa9_low);
  //! NASA-9 high-temperature coefficients, one 9-coefficient record per
  //! species.
  ADD_ARG(Nasa9CoeffTable, nasa9_high);
  //! NASA-9 range mid-point temperature [K], one value per species.
  ADD_ARG(std::vector<double>, nasa9_Tmid);

  //! Opt-in: use NASA-9 polynomials for cp/cv/internal-energy of species that
  //! carry NASA-9 data (gives T-dependent cv, e.g. H2 rotational/vibrational).
  //! Default false -> constant-cref_R baseline (bit-identical to before). Gas
  //! entropy follows it, referenced to T0 = 300 K.
  ADD_ARG(bool, use_nasa9_cp) = false;

  //! Opt-in: first-principles rotational partition-function
  //! cp/cv/internal-energy for an explicit species named "H2" (theta_rot
  //! = 87.55 K). Captures H2 rotational freezing below ~150 K and, in
  //! "equilibrium" mode, the ortho<->para conversion peak near 50 K that NASA-9
  //! (a 200-1000 K combustion fit) cannot represent. Parameter-free; overrides
  //! NASA-9 for the H2 species; gas entropy follows it. Default false.
  ADD_ARG(bool, use_h2_cp) = false;
  //! H2 ortho-para mode: "equilibrium" (ortho<->para equilibrates -> conversion
  //! peak; default), "normal" (fixed 1:3 para:ortho, no peak) or "frozen"
  //! (para fraction at f_eq(T), no conversion heat; cp only: energy, entropy,
  //! VU->T, UV and adiabat refuse it).
  ADD_ARG(std::string, h2_cp_mode) = "equilibrium";
};
using SpeciesThermo = std::shared_ptr<SpeciesThermoImpl>;

void populate_thermo(SpeciesThermo thermo);

//! Append species `id` of the registry (cref_R, uref_R, sref_R, the nasa9
//! tables, name and weight) to `thermo`'s per-species tables.
void append_species_thermo(SpeciesThermo const& thermo, int id);

void check_dimensions(SpeciesThermo const& thermo);

//! Merge species records; global heat-capacity policy is owned by thermo1 and
//! copied unchanged. thermo2 contributes species records only.
SpeciesThermo merge_thermo(SpeciesThermo const& thermo1,
                           SpeciesThermo const& thermo2);

//! The species registry (defined in species.cpp): the one declaration of
//! these globals; readers include this header instead of redeclaring them.
extern std::vector<std::string> species_names;
extern std::vector<std::string> species_phases;
extern std::vector<double> species_weights;
extern std::vector<double> species_cref_R;
extern std::vector<double> species_uref_R;
extern std::vector<double> species_sref_R;
extern bool species_initialized;
extern std::vector<std::array<double, 9>> species_nasa9_low;
extern std::vector<std::array<double, 9>> species_nasa9_high;
extern std::vector<double> species_nasa9_Tmid;

}  // namespace kintera

#undef ADD_ARG
