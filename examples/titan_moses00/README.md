# Titan moses00 photochemistry

Run the Titan column with 87 species, 521 network reactions and 91 levels.
The example checks the historical Kintera results and plots eight species
against the KINETICS-base reference and Cassini/Huygens observations.
All model inputs, cross sections, reference tables and observations are here.

For the spherical transport comparison and step refinement, see
[the corrected transport run](#compare-the-corrected-transport-with-kinetics-base).

For local positive-ion chemistry, see [the paired UV runs](#compare-uv-responses-with-and-without-ions).

For molecular anions, secondary ionization and aerosol mass sources, see
[the haze sensitivity experiment](HAZE.md).

## Run

From the repository root, use an environment with Kintera installed and
Matplotlib available. To reproduce the tested Linux environment with the
published Kintera 2.7.4 wheel, start with a fresh Python 3.10 environment.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r examples/titan_moses00/requirements.txt
python examples/titan_moses00/run_moses00.py
```

The calculation runs on the CPU in float64. The Linux binary wheels used here
require the CUDA libraries bundled with the default Linux PyTorch installation.
A GPU is optional. If you built Kintera from this checkout, keep that installation
and skip the wheel installation above.

The command writes to `examples/titan_moses00/output/`. Use `--output-dir DIR`
to choose another directory. Inputs are always relative to this example.

| File | Contents |
| --- | --- |
| `rates.csv` | First-reactant loss diagnostic in cm⁻³ s⁻¹ for 468 reactions at L20, L40, L60 and L80 |
| `ratios.csv` | Final Kintera concentration divided by the KB reference for nine species at L40, L60, L70 and L80 |
| `profiles.npz` | Species names, altitude in km, density in cm⁻³, temperature in K and two 91 × 87 concentration arrays in cm⁻³ |
| `fig_titan_ss_match.png`, `fig_titan_ss_match.pdf` | Vertical mixing ratios for CH₄, C₂H₂, C₂H₄, C₂H₆, C₃H₈, C₄H₂, HCN and HC₃N |

Use `--rates-only` for a short check or `--no-plot` for the full calculation
without Matplotlib. Run `python examples/titan_moses00/plot_profiles.py`
to redraw the figure from saved profiles.

## What the comparison measures

1. Evaluate each active thermal or photolysis source separately at the input
   atmosphere (`atm.titan.moses00.kt.inp`, identical to `fort.50.kt.v2`).
   The historical diagnostic uses the negative tendency of the first
   reactant divided by its stoichiometric coefficient. It checks 1,872
   values against [rates.tsv](rates.tsv).
2. Load the converged KINETICS-base (KB) mixing ratios from `case/fort.7.kt`
   and convert them to number densities. Keep M at the gas density and
   JDUST at zero. Evolve 60 varying species with 26 fixed species plus M.
   Use core chemistry with radical photolysis, omit the XSCN block and
   disable UPDATE_CHEMB as in the original neutral model.
3. Advance 60 backward Euler steps spaced geometrically from 0.001 to
   10,000,000 seconds with Cheng molecular diffusion and `mr_hybrid` transport.
   Compare 36 ratios against [ratios.tsv](ratios.tsv). For example, the L40
   values are about 0.6410 for CH₃, 1.8036 for C₆H₆ and 0.6932 for C₃H₃.

Level numbers are zero-based. Both checks use a relative tolerance of 1e-6,
with absolute tolerances of 1e-30 for rates and 1e-9 for ratios near zero.
A mismatch returns a nonzero exit status. The reference tables stay unchanged.

The 60 steps cover about 0.98 simulated years of relaxation from a supplied
KB solution. Agreement with the historical run does not establish independent
convergence. Differences from KB persist aloft, particularly for C₄H₂
and HC₃N. The figure uses the original shared mask of positive Kintera
mixing ratios and KB mixing ratios above 1e-15.

## Compare the corrected transport with KINETICS-base

The original script above remains the historical regression. The new
[run_transport.py](run_transport.py) uses the Python modules in this checkout.
After installing the pinned requirements, run the following from the repository
root on Linux. The small launcher links the checkout's Python code and the
installed 2.7.4 native libraries in a temporary directory. It leaves the wheel
unchanged. With a native build of this branch, omit `"$case/with_checkout.py"`
and run the corresponding script in the example directory directly.

```bash
case=examples/titan_moses00
out="$case/output"
python "$case/with_checkout.py" run_moses00.py --no-plot --output-dir "$out/legacy"
python "$case/with_checkout.py" run_transport.py --output-dir "$out/corrected"
python "$case/plot_profiles.py" --output-dir "$out/corrected" --historical-dir "$out/legacy"
```

The default comparison uses the same 30,947,775.7 seconds and the same
`fort.7.kt` initial mixing ratios at the common levels. It advances the 82
physical nodes L9–L90 (49–1,527 km, NALT1=10 in Fortran). The historical
rate check still uses all 91 input levels. The KB reference comes from the
bundled output of the original run. No external KB installation is needed.

- [COEFF1](../../python/kinetics_base/titan/coeff1.py) follows the
  [neutral Titan Fortran routine](https://github.com/cshsgy/UM-TITAN/blob/9a5a0804090929e72b34001b3702d05d2dace565/photochem/baseline/model/titan_moses00/case/COEFF1.f90)
  with zero wind and thermal diffusion factor. It evaluates Cheng diffusion
  at each face and uses the log density gradient, temperature correction,
  lower-node gas mass and spherical shell factors. The atmospheric gradient
  already accounts for stratification. The separate gravity-only control
  uses `g(z) = 135 (2575 / (2575 + z_km))²` in historical `mr_hybrid`.
- The PUN header supplies five atom masses. The example reads all five atom
  counts directly because the 2.7.4 PUN reader treats the H count as a mass.
  M and condensates are excluded from the gas mass mean.
- The two boundary half cells use the KB 3/4 and 1/4 weights for local
  chemistry and storage. Fluxes use planetary surface area, velocities use
  local area and lower type 3 uses the limiting velocity. Only the bottom
  CH₄ mixing ratio is prescribed (0.014). Escape at the top uses 1,000 cm/s.
- Each backward Euler step updates opacity, chemistry and transport until
  the largest concentration change divided by
  `max(new, current) + 1e-18 * density` is below 1e-6. The step fails after
  16 iterations or if an accepted mixing ratio is below −1e-18 before
  clipping. The 60-step run took 194 linear solves. The most negative
  accepted mixing ratio before clipping was about −6e-49.

### Controls and results

```bash
python "$case/with_checkout.py" run_transport.py --radial --output-dir "$out/radial-run"
python "$case/with_checkout.py" run_transport.py --pin-ch4 --output-dir "$out/held"
python "$case/with_checkout.py" run_transport.py --single --output-dir "$out/once"
python "$case/with_checkout.py" run_transport.py --substeps 2 --output-dir "$out/refined"
python "$case/with_checkout.py" run_transport.py --extra-steps 60 --output-dir "$out/extended"
```

Each directory contains `ratios.csv` (Kintera/KB, undefined for zero KB)
and `profiles.npz`. The COEFF1 files include the original zero-based level
numbers, step sizes, iterations, scaled changes, pin mask and steady equation
residual in cm⁻³ s⁻¹ (NaN on prescribed rows). Use `levels` to select nodes.

The error statistics below use the 217 absolute log₁₀ ratios at L60–L90 for
C₂H₂, C₂H₄, C₂H₆, C₃H₈, C₄H₂, HCN and HC₃N. CH₄ is reported separately
because its historical profile was prescribed. All errors are in dex.

| Run | Median | Mean | 90th percentile | L80 CH₄ | L80 C₃H₈ | L80 C₄H₂ | L80 HC₃N |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Historical | 0.6360 | 0.8413 | 2.1239 | 1 fixed | 0.0847 | 0.00449 | 0.0188 |
| Gravity only | 0.4179 | 0.4091 | 0.7399 | 1 fixed | 1.6771 | 0.1887 | 0.1742 |
| COEFF1, CH₄ held | 0.5329 | 0.4195 | 0.7862 | 1 fixed | 0.8417 | 0.1619 | 0.1609 |
| COEFF1, one solve per step | 0.4643 | 0.3996 | 0.7825 | 1.4125 | 0.8334 | 0.1694 | 0.1428 |
| COEFF1, iterated | 0.4647 | 0.3999 | 0.7805 | 1.4130 | 0.8331 | 0.1705 | 0.1419 |
| COEFF1, half steps | 0.4656 | 0.4080 | 0.8040 | 1.4164 | 0.8378 | 0.1614 | 0.1370 |
| COEFF1, extended to 19.99 years | 0.4586 | 0.5797 | 1.2622 | 1.4640 | 0.7913 | 0.0510 | 0.0690 |

The original schedule covers 0.98 Earth years. Halving every step changes
the eight plotted species above L59 by a median 0.54% and at most 5.40%.
The longer run shows continued evolution, particularly in C₄H₂ and HC₃N.
Convergence of individual steps does not establish a common steady state.
Large differences also remain outside the plotted set. For example the
60-step C₆H₆ ratio at L80 is about 1.1e-6.

The [transport tests](../../tests/test_titan_transport.py) check shell
conservation, diffusive equilibrium, boundary fluxes, coupling and sample
coefficients from the Fortran routine. A standalone comparison at the
restart, with the neutral auxiliary corrections disabled, matched the
sparsity of all 14,640 nonzero vertical entries for 60 evolving species.
The largest relative coefficient difference was 6.1e-7. This check covers
the vertical stencil including the end cells, before external boundary
sources and chemistry.

## Compare UV responses with and without ions

Use the environment above and run these commands from the repository root.
The example includes the ion table and the photoionization data. Each run
starts with the same neutral KB restart, transport, fixed species and
boundary conditions. The ion runs start with zero charge carriers.

```bash
case=examples/titan_moses00
out="$case/output/uv"
for band in base euv lya fuv all; do
    python "$case/with_checkout.py" run_transport.py --spectrum "$band" \
        --output-dir "$out/neutral-$band"
    python "$case/with_checkout.py" run_transport.py --spectrum "$band" --ions \
        --output-dir "$out/ions-$band"
done
python "$case/with_checkout.py" summarize_uv.py "$out"
```

For a shorter comparison, use `base euv` in the loop and append
`--euv-only` to the summary command. For time-step refinement, give
both transport commands `--substeps 2` and use a fresh output directory.

The `euv` run multiplies the incident flux below 1000 Å by 6, `lya`
multiplies 1200–1230 Å by 2.9 and `fuv` multiplies 1500–2100 Å by 1.25.
The `all` run applies all three changes. These are band perturbations
with the same atmospheric temperature profile. The last step is 10⁷ s.
The cumulative elapsed time is 3.09478 × 10⁷ s.

### What the ion option includes

- The neutral mechanism stays in place. The added network contains 46
  singly charged positive ions, 24 primary photoionization branches,
  586 ion-neutral reactions and 129 electron recombination channels.
  All 739 added channels conserve atoms and charge before fixed rows
  and external boundaries are applied.
- The neutral and ion channels use the same attenuated photon flux.
  For each absorber and wavelength, the neutral dissociation channels
  retain their original cross sections. If the ion branches exceed the
  remaining absorption, they are scaled down in proportion to their
  partial cross sections. Secondary electron energy bins are excluded.
- The ion densities evolve locally in each layer. Electron density equals
  the sum of cation densities. The Jacobian includes that dependence.
  At each nonlinear iteration a Schur complement eliminates the local
  ion corrections, and the COEFF1 solve includes their feedback on
  neutrals. The ion update uses the same relative tolerance as the neutral
  update with a 10⁻¹² cm⁻³ floor in the denominator. An accepted ion
  density below −10⁻¹² cm⁻³ before clipping fails the run.
- The rate coefficients use the KB temperature convention with the
  neutral temperature for all reactants, including electrons. This
  experiment omits ion transport, negative ions, secondary electron
  impact, aerosol growth and condensation. The original upper-boundary
  nitrogen fluxes remain prescribed. The neutral KB profile provides
  an initial condition and has no ion reference to validate against.

### Reading the results

`uv.csv` reports end-of-run values. Column integrals use COEFF1 shell
volumes per unit surface area with endpoint averaging. Each `relative_prod`
uses its own network's base spectrum as the denominator. The `PROD` tracer
has only neutral production channels in this example. Ion chemistry affects
it through the changing neutral abundances. The ion contribution to benzene
production includes both a gross source and a net source after subtracting
ion reactions that consume benzene. Neither proxy measures aerosol mass.

Each ion `profiles.npz` adds `ion_species`, `c_ions` and `electron_density`
in cm⁻³, plus `ion_production`, `recombination`, `ion_benzene_source`,
`ion_benzene_net` and `charge_budget_error` in cm⁻³ s⁻¹. The last field is
the final backward Euler change in total cations per second minus primary
production plus recombination. The summary integrates its absolute value
and divides by the integrated pair production. Both networks store
`prod_source` and the selected `spectrum`.

### Measured sensitivity

The 60-step results below are ratios to the corresponding base spectrum.
The last two columns count only ion reactions that produce or consume C₆H₆.
Their denominator is the corresponding base gross or net ion source.

| Spectrum | Neutral PROD | PROD with ions | Ion pairs | Gross ion source of C₆H₆ | Net ion source of C₆H₆ |
| --- | ---: | ---: | ---: | ---: | ---: |
| EUV ×6 | 0.9883 | 0.9890 | 6.004 | 1.180 | 1.024 |
| Lyα ×2.9 | 1.0049 | 1.0051 | 0.998 | 1.256 | 1.272 |
| FUV ×1.25 | 1.3081 | 1.3079 | 1.000 | 1.015 | 1.016 |
| All three | 1.3081 | 1.3090 | 5.983 | 1.010 | 0.879 |

In the base run, turning on ions changes the PROD column rate from
3.9316 × 10⁷ to 3.9351 × 10⁷ cm⁻² s⁻¹. About 92% of this rate comes from
below 500 km. The electron maximum occurs at 1014 km.
It rises from 1166 to 2891 cm⁻³ under enhanced EUV. The base primary
production rate is 1.689 × 10⁷ pairs cm⁻² s⁻¹. The relative charge budget
error is below 10⁻⁹ for all five spectra.

For the base spectrum, ions raise the C₆H₆ column on nodes at or above
800 km from 3.71 × 10⁹ to 4.35 × 10¹¹ cm⁻². Even with ions the L80 benzene
density reaches only 1.7% of the KB restart value. Large relative changes
can coexist with a large absolute model discrepancy. The seven-species
L60–L90 median difference defined above decreases from 0.465 to 0.332 dex.
These are transient sensitivities of this reduced network.

Halving each time step gives an EUV/base PROD ratio of 0.9895 with ions
and 0.9887 without them. The pair-production ratio is 6.005. The high
altitude benzene enhancement is less precise. At the base spectrum the
column above 800 km falls by 30% in the neutral control and 4% in the
ion case on refinement, changing the ion/neutral ratio from 117 to 162.
The EUV/base ratio for the net ion source of benzene changes from 1.024
to 0.995, so the sign of that small effect is unresolved.

### Origin of the reduced ion table

[cheng_ions.csv](data/model/kindata/cheng_ions.csv) retains IDs from
`examples/titan/kindata_yy_clean/Cheng_ions_c6h7+_v3_H2CN.pun` at the
KINETICS-base commit below. The table stores repeated species explicitly
and uses cm³ s⁻¹ for the binary coefficients. With T₀ given by `Tmin`,
the rate law is `A * (max(T, T0) / T0)**b * exp(C / T)`.

[ion_data.py](ion_data.py) documents the extraction. Starting with positive
binary rates involving a cation, the filter drops 157 channels with missing
species, 12 with inconsistent atom or charge counts and five with unsupported
rate laws. Channel 1705 has a unit coefficient over nine orders of magnitude
above its sibling channels. It is omitted pending verification. Nine more
channels fall outside the connected subset with direct recombination.
For example, NH₄⁺ recombination requires NH₃ or NH₂, both absent from
moses00. Including the NH₄⁺ formation channels without those sinks can trap
most of the positive charge. To regenerate the table if you have the
upstream PUN, run `python "$case/with_checkout.py" ion_data.py "$pun" --output regenerated.csv`.
Normal runs read the bundled CSV directly.

## Data and provenance

- [UM-TITAN baseline](https://github.com/cshsgy/UM-TITAN/tree/9a5a0804090929e72b34001b3702d05d2dace565/photochem/baseline)
  supplies the model, converged profile, observations and comparison procedure.
  The plotted observations are the Huygens GCMS methane range (Niemann et al.
  2010), Cassini INMS methane measurements (Magee et al. 2009, binned every
  75 km) and Cassini CIRS limb retrievals (Vinatier et al. 2009, T23 at 3.5° N).
- The Cheng catalog and its 499 distinct cross-section files come from
  `cshsgy/KINETICS-base`, commit `b4374c0846ba208866c13906d73796229298ea3d`,
  under `examples/titan/`. The included data suffice for offline runs.
- The two tables preserve the values from the
  [Kintera regression fixture](https://github.com/chengcli/kintera/blob/c31a03c98c3ae1d802d2d470e76299ff281f9198/openspec/changes/unify-titan-chem-onto-core/fixtures/moses00_baseline.json).
