# Titan haze sensitivity to the UV spectrum

This experiment estimates the **mass supplied to haze** by four reaction
families. It compares matched neutral and charged runs. The conversion of
large products into persistent particles is uncertain. The default assumes
unit retention for the selected terminal particle channels, an upper estimate for those
channels at the calculated gas composition. It gives no bound on omitted
chemistry, particle size, optical depth or the steady aerosol burden.

## Run the comparison

Use the [example environment](README.md#run). From the repository root,
run the three cases with identical transport, reference profiles and
time steps. The first two use identical neutral sinks. The third returns
H to the gas and tracks gas-phase dinitriles separately. The charge
carriers start at zero. The old
`--ions` option without `--haze` still runs the cation-only example without
the new gas losses.

```bash
case=examples/titan_moses00
out="$case/output/haze"
for mode in neutral full dinitrile; do
  for band in base euv lya fuv all; do
    python "$case/with_checkout.py" run_transport.py --haze "$mode" \
      --spectrum "$band" --output-dir "$out/$mode-$band"
  done
done
python "$case/with_checkout.py" summarize_haze.py "$out"
```

For the intermediate networks, ion fragmentation and time-step checks,
run these controls in the same environment.

```bash
for band in base euv; do
  for mode in primary impact; do
    python "$case/with_checkout.py" run_transport.py --haze "$mode" \
      --spectrum "$band" --output-dir "$out/$mode-$band"
  done
  python "$case/with_checkout.py" run_transport.py --haze full --ion-sticking 0 \
    --spectrum "$band" --output-dir "$out/fragment-$band"
  python "$case/with_checkout.py" run_transport.py --haze full --substeps 2 \
    --spectrum "$band" --output-dir "$out/refined-$band"
done
python "$case/with_checkout.py" summarize_haze.py "$out"
```

| `--haze` | Gas losses to large products | Primary cations | Electron impact | Anions |
| --- | --- | --- | --- | --- |
| `neutral` | yes | off | off | off |
| `primary` | yes | yes | off | off |
| `impact` | yes | yes | yes | off |
| `full` | yes | yes | yes | yes |
| `dinitrile` | updated CN + C₂H₃CN | yes | yes | yes |

The final 60-step sample is at 30,947,776 s. The last step itself is
10⁷ s. The summary includes the sample closest to 10⁷ s and its actual
time, the final instantaneous rate and the full time average. The
`--substeps 2` runs split each step into two equal intervals.

## Measured UV response

The table uses `--haze dinitrile` and the last accepted state of the
60-step calculation. Each entry is the column rate divided by the base
rate at the same assumed C₄H₂N₂ retention. The other terminal products
have unit retention. These are scenarios with the same gas calculation.

| Incident spectrum | 0% | 10% | 100% | Gas C₄H₂N₂ production ratio |
| --- | ---: | ---: | ---: | ---: |
| EUV (<1000 Å) ×6 | 1.013 | 1.133 | 1.985 | 5.618 |
| Lyα (1200–1230 Å) ×2.9 | 0.992 | 1.026 | 1.274 | 2.330 |
| FUV (1500–2100 Å) ×1.25 | 1.204 | 1.201 | 1.180 | 1.093 |
| All three | 1.203 | 1.641 | 4.748 | 17.994 |

At zero C₄H₂N₂ retention the base mass source is 1.983 × 10⁻¹⁵ g cm⁻² s⁻¹.
Polyynes supply 98.3% and nodes below 500 km supply 84.3%. The separate
C₄H₂N₂ gas source is 5.305 × 10⁻¹⁶ g cm⁻² s⁻¹. Its downstream fate dominates
the uncertainty in the three-band response. With 10% retention the combined
ratio grows from 1.411 at 9.60 × 10⁶ s to 1.641 at 3.09 × 10⁷ s. The
ratio of the time-averaged rates is 1.504. None of these fractions has
been calibrated to an observed aerosol flux.

### Which charged processes matter here?

To separate effects on chemistry, the controls below all use the same
older nitrile polymer prescription. This treats the entire CN + C₂H₃CN
product as polymer and uses a different rate law from `dinitrile`.

| 60-step EUV ×6 control | End-of-run mass source / corresponding base |
| --- | ---: |
| Neutral | 1.50027 |
| Add primary cations | 2.01662 |
| Also add local N₂ impact | 2.01954 |
| Also add anions, fragment all pairs | 2.01929 |
| Include heavy ion-pair capture | 2.01929 |

With this prescription, primary ion chemistry amplifies the EUV effect
through the gas network. Secondary ionization and direct heavy ion-pair
capture have small effects on the integrated source. In the base case
the local yield model gives about 9.93 × 10⁴ secondary pairs versus
1.69 × 10⁷ primary pairs cm⁻² s⁻¹. Even with unit sticking, the direct
capture term supplies less than 0.001% of the base mass source. These
numbers apply only to the selected small anions and simplified impact
model. They do not constrain growth on large charged particles.

For `full`, halving each step changes the EUV ratio from 2.019 to 2.062.
This check covers the polymer prescription. The gas-dinitrile cases use
the original 60 steps. Across all 23 runs, both final charge-budget
errors are below 10⁻⁹ when pair production is nonzero.

## What enters each reservoir

[Implementation](haze.py) · [Coupled solver](ions.py) · [Column integration](summarize_haze.py)

The gas losses are inside the implicit solve. Each terminal event removes
the reactants, returns any gas fragments, and assigns the remaining C, H
and N mass to one family. Unit retention assigns this mass to an inert
aerosol reservoir initially empty. Gas densities and reaction rates are
updated at every iteration. The postprocessor integrates each accepted
source over its step and sums COEFF1 shell volumes per surface area,
including the original endpoint weights.

| Family | Gas reactions | Mass accounting |
| --- | --- | --- |
| Polyyne | C₂H + C₈H₂, C₄H + C₆H₂ or C₈H₂, C₆H + C₄H₂, C₆H₂ or C₈H₂ | Use the six existing C₁₀–C₁₄ channels to PROD at their native rates, including inactive channels. Exclude other PROD entries. |
| Aromatic | C₂H + C₆H₆ → C₈H₆ + H | Only C₈H₆ enters the terminal pool. H returns to gas. |
| Nitrile | CN + C₂N₂, C₂H₃CN or C₄N₂ | Retain the combined mass as a polymer precursor. |
| Ion pair | Cation + molecular anion with at least eight carbon atoms in total | A selected fraction enters the heavy pool. The remainder fragments back into neutrals. |

The polyyne selection and three nitrile rate laws follow the pathways in
[Wilson & Atreya (2003), Table 1](https://websites.umich.edu/~atreya/Articles/2003_Chemical_Sources.pdf#page=3).
The ethynyl–benzene rate is from [Goulay & Leone (2006)](https://pubmed.ncbi.nlm.nih.gov/16451020/),
extrapolated below 105 K. We assume the [phenylacetylene product channel](https://www.sciencedirect.com/science/article/abs/pii/S0009261408007057).
The reaction measurement constrains removal of C₂H and benzene. It does
not establish a particle yield. No phenylacetylene recycling is modeled.

### Gas-phase dinitrile control

The `full` option uses a polymerization hypothesis for CN + C₂H₃CN.
[Crossed-beam and kinetics results, Tables 3 and 4](https://pmc.ncbi.nlm.nih.gov/articles/PMC9189926/)
favor H elimination with gaseous C₄H₂N₂ isomers. Neither dataset fixes
how efficiently these molecules ultimately join the haze.

The `dinitrile` run uses the sum of the three fitted H-elimination
channels (1a–1c) in the 51–150 K and 151–300 K intervals. This is the
published power-law fit, whose value at 175 K is 4.01 × 10⁻¹¹ cm³ s⁻¹
compared with the authors' individual calculation of 4.17 × 10⁻¹¹.
Each reaction returns one H atom and supplies one C₄H₂N₂ molecule to an
unresolved gas reservoir. Isomer-specific chemistry and return reactions
from that reservoir are absent. All other channels are unchanged.

Choose `--dinitrile-retention` between 0 and 1 at analysis time to route
that fraction of the gas reservoir to the nitrile pool. The default is
zero. The command below uses an illustrative 10% and leaves every other
family at unit retention.

```bash
python "$case/with_checkout.py" summarize_haze.py "$out" \
  --dinitrile-retention 0.1 --output "$out/ten-percent.csv"
```

Two additional controls address different uncertainties.

- `--ion-sticking` changes the chemistry. The threshold of eight carbons
  and probability of forming a stable large product are modeling choices.
  Setting this probability to zero returns all mutual-neutralization
  products to the gas. Rerun the solver to change it.
- `--retention` changes the fraction of each terminal pool that becomes
  aerosol after leaving the resolved gas. The balance remains unresolved
  material. The four fractions are ordered as in the table. For example,
  exclude all aromatic products from the particle budget while keeping
  the gas losses fixed with the following command.

```bash
python "$case/with_checkout.py" summarize_haze.py "$out" \
  --retention 1 0 1 1 --output "$out/no-aromatic.csv"
```

## Charged chemistry

All modes use the original Titan neutral background, UV attenuation,
temperature profile, fixed species and boundary fluxes. The primary
network is [the 46-cation subset](README.md#what-the-ion-option-includes).
With anions, electron density is the sum of positive ions minus the sum
of negative ions. Both signs enter the chemical Jacobian before eliminating
the charged corrections. Positive-ion loss includes electron recombination
and mutual neutralization. Attachment and detachment exchange charge
between electrons and anions.

**Electron impact.** The local approximation integrates the energy left
in photoelectrons from each primary branch. Its appearance threshold is
approximated by the longest nonzero wavelength in that branch's partial
cross section. For excess energy E in eV the assumed number of additional
N₂⁺ and electron pairs is `max(E - 15.58, 0) / 34.1`. The threshold uses
the [N₂ ionization energy](https://webbook.nist.gov/cgi/cbook.cgi?Formula=N2&NoIon=on&cIE=on&cTG=on).
The denominator uses the high-energy Titan value in
[Simon Wedlund et al. (2011), Table 1](https://angeo.copernicus.org/articles/29/187/2011/).
The linear turn-on is an approximation, especially below 100 eV.
N₂ is a fixed background gas. There is no external electron precipitation,
electron transport or explicit electron impact on CH₄.

**Negative ions.** C₂H⁻, C₄H⁻, C₆H⁻, CN⁻ and C₃N⁻ undergo radiative
attachment, photodetachment, associative detachment with H, proton
transfer, chain growth or mutual neutralization as applicable. The
coefficients and electron affinities use
[Vuitton et al. (2009), Tables 1–3](https://space.physics.uiowa.edu/~dag/publications/2009_NegativeIonChemistryInTitansUpperAtmosphere_PSS.pdf#page=5).
For each cation–anion pair the total neutralization rate coefficient
is 10⁻⁷ cm³ s⁻¹. For the fraction returning to gas we assume the anion
releases its parent radical and the cation follows its normalized
electron-recombination branching fractions. This choice conserves atoms.
Electron temperature equals the supplied gas temperature.

**Dissociative attachment.** An electron above 1.85 eV, or a secondary
electron, gets one chance to attach to HCN and yield CN⁻ + H. The
one-pass probability is `n(HCN) σHCN / (n(HCN) σHCN + n(N2) σloss)`.
We use the [measured peak cross section](https://journals.aps.org/pra/abstract/10.1103/PhysRevA.82.010701)
of 9.4 × 10⁻¹⁸ cm² and assume an effective competing loss cross section
of 10⁻¹⁶ cm². The latter is a scenario parameter. This treatment does
not resolve the low-energy electron spectrum.

## Diagnostics and limits

- `profiles.npz` stores `haze_sources[step, layer, family]` in g cm⁻³ s⁻¹,
  the family order, the charged species and signs, electron density and
  final local primary, impact, attachment and neutralization rates. The
  `dinitrile` runs also store `dinitrile_source[step, layer]` in g cm⁻³ s⁻¹.
- `haze.csv` reports all rates per cm² of Titan surface, masses in grams,
  densities per cm³ and dimensionless ratios to the matched base spectrum.
  The budget errors integrate the absolute final-step imbalance in
  positive charge or free electrons relative to total ion-pair production.
- PROD is a count rate. It is reported separately and is never added to
  the mass estimate. The column above 800 km uses nodes at or above that
  height. Fractions below 500 km use nodes strictly below that height.
- This calculation omits aerosol feedback on radiation, size evolution,
  sedimentation, evaporation, condensation, ion transport and charged
  particle growth beyond the specified sinks. It is a transient
  sensitivity experiment. Comparing it to the neutral KB restart cannot
  validate aerosol production.
