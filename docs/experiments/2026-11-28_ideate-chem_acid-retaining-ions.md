---
date: 2026-11-28
line: ideate-chem
arm: acid-retaining-ions
status: completed
result: W1 S/P elemental oracle +.01637 falls to +.00026 after eligible site-retained graph and scan gates, with zero exact-mass native truth votes on all three panels.
topics: forward-model, formula-adduct, np-chemistry, eval-protocol
---

## 2026-11-28: acid-retaining-ions (ideate-chem)

Question, prediction, treatment and control, data and code, evaluation (docs/history/README.md#record-format).

### Predictions before reading retained acidic-group products

1. An informative sulfate or phosphate fragment keeps the
   conjugation handle plus a distinct part of the carbon
   scaffold. The generic sulfate or phosphate product
   locates the group chemically and says little about
   position. Use exact formula differences and require a
   distinct connected product. A salt or sulfonate can
   produce superficially related masses.
2. A common low-energy loss could hide a site-specific
   path because every case that enters it loses the site.
   Quantify site-retaining support separately from the
   useful compositional marker before counting joint ions.
3. In-source products can be spectra of a lower-mass
   species rather than daughters of the proposed parent.
   Natural-product experts compare coelution or acquire
   a precursor-purity series. The held tapes lack these
   measurements. A candidate-neutral permissive marker
   vote and mass-sideband checks diagnose easy false hits.
4. A conditional negative-ion site model could prune
   the possible ester acceptors of a proposed novel core.
   Without a recovered core and intact-group witness
   this prunes a labelled molecule retrospectively.

Project the fixed same-formula losses and physical pairs
containing S or P. A graph motif requires a carbon–oxygen–
S/P attachment with at least three terminal or bridging O
neighbors on the central atom, four for S, and no direct
C–S/P bonds at the center. Use the cached two-cut fragment
formulas or bounded connected one- and two-cut components
for intact conjugate and attached carbon. Test H-normalized
negative masses. Hold the elemental precursor, candidates,
carrier and graph-profile gates fixed in the right, matched
foreign and signed NP500 comparisons. Compare site-retained
ion evidence by itself and with a class marker or exact
SO3/HPO3 exit in the same scan. Use ±.031 Da sidebands.
The isotope-labelled sugar phosphate work cautions against
equating a formula with a unique carbon ancestry.

Predict total W1 error weight recoverable at rank one below
+.01 even granting every S/P formula (P=.80), fewer than
ten graph-discordant native loss owners with eligible
negative spectra across all panels (P=.75), and no robust
truth vote when both archived Forward-v4.0 and provenance
are adverse (P=.85). Kill a standalone rule if the elemental
oracle is below +.01. Treat an intact group as a candidate
generation constraint only after productive positional
evidence with a valid wrong-spectrum comparison.

[Original motif assay](2026-11-28_ideate-chem_diagnostic-pairs.md) ·
[Quercetin sulfate standards](https://pmc.ncbi.nlm.nih.gov/articles/PMC6625178/) ·
[Isotope-labelled sugar phosphate fragments](https://pmc.ncbi.nlm.nih.gov/articles/PMC5477699/) ·
[Distinct activation for phosphate localization](https://pubmed.ncbi.nlm.nih.gov/12069245/)

Forecast 4–25 CPU-s and .15–.6 GiB anon. The elemental
screen floor is .3 CPU-s, and the indexed graph, spectra
and control projection needs about 1 CPU-s. Two CPUs and
3 GiB including file cache. No H2, new V4 examples or fits.

### 2026-11-28 measured result

The S/P elemental screen admits 50/349 native W1 losses,
0/78 H1 and 6/118 NP500. W1's elemental rank-one oracle
is +.01637, above the forecast of +.01 and below the
net +.02 decision threshold. H1 has no qualifying pair.
Among 44 graph-readable W1 native losses, five have
different possible site-retained products. One has a
high-resolution [M−H]− scan. The candidate-specific
product votes zero at the exact mass, and the +.031 Da
sham votes for truth. That case supplies at most +.000264
under perfect promotion, or +.000081–.000129 after the
absence stress. Forward-v4.0 already favors its truth.
NP500 has one differing graph pair without an eligible
negative native scan.

On the physical roster the marker-plus-retained product
votes zero in both directions. The retained product alone
votes once for a W1 rival and zero for truth across 12
eligible contrasts. Three NP500 physical pairs give
signed paired direction .000, with all three abstaining.
No matched foreign bag survives for an eligible pair.
Exact class marker calculations are sulfate m/z 96.960103
and phosphate m/z 96.969619. The graph routine recognizes
one cached phenyl sulfate fixture. Three other literal
fixture spellings were unavailable in that cache.

Forecasts for low joint gate coverage and no robust
adverse residual held. Brier .2417. Job 29964 used
1.50 CPU-s and .206 GiB page-cache-adjusted anon.
A failed preflight used graph-cache row IDs with the
molecule store. The completed job resolves row IDs in
each owning store. The output is
`data/tmp/ideate_chem_20261128/acid-retaining-pairs.parquet`
with the reduction in `acid-retaining.log`.

Failure locus: data. Element presence is wider than
intact-site observability. Native coverage and exact peak
support are too small for the standalone mechanism.
