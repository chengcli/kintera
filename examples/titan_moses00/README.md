# Titan moses00 photochemistry

Run the Titan column with 87 species, 521 network reactions and 91 levels.
The example checks the historical Kintera results and plots eight species
against the KINETICS-base reference and Cassini/Huygens observations.
All model inputs, cross sections, reference tables and observations are here.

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
