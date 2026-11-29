---
date: 2026-11-28
line: ideate-chem
arm: paired-carrier-products
status: completed
result: True-spacing carrier product pairs gave zero right-directed W1/H1 native votes and two truth votes against three rival votes on NP500 physical; W1 oracle for any observed pair +.00025.
topics: forward-model, formula-adduct, np-chemistry, eval-protocol
---

## 2026-11-28: paired-carrier-products (ideate-chem)

### Predictions before reading single-scan carrier contrasts

1. A single MS2 spectrum can contain products corresponding
   to two stable charge-carrier assignments for one neutral
   composition. Chloride retention versus HCl loss and
   ammonium retention versus NH3 loss are straightforward
   examples. A candidate predicts both from the same
   neutral formula rather than assigning unrelated
   fragments to the two peaks. Test this first.
2. A sodium precursor could give an apparent sodium/proton
   product pair through separate atom-balanced fragmentation
   routes or an interfering ion. A measured mass gap
   cannot tell those mechanisms apart. Shift the partner
   axis by ±.05 Da and require the exact same carrier in
   the matched foreign control.
3. Independently measured protonated spectra can validate
   an underlying neutral fragment but many molecules
   lack the second scan. The single-scan method uses
   one recorded precursor and instantiates two possible
   directions for charge retention. The multicarrier
   archive results address a separate observation requirement.
4. A parent-only de-adduction peak helps validate the
   precursor and carrier. With one molecular formula
   across both candidates, that full-parent peak cannot
   localize a bond. Exclude the parent and near-parent
   region from ranking contrasts.

Read complete cached fragment formula tables for fixed
same-formula drawings. Use coherent formula ±2 H states and
exact recorded adducts. Test parent-relative partners from
p(+Na), p(+NH4), and p(+Cl) as alternatives to the lighter
protonated or deprotonated member. In each same scan require
the lower and higher masses of one neutral fragment within
8 ppm and .001–.004 Da bounds, both at ≥2.5% base.
Use a lower member alone as the permissive geometry
control. Compare evidence on right, metadata-matched foreign
bags and the signed NP500 swap, with exact candidate identities
and fixed priors. No fitting, predicted intensities or arbitrary
novel fragment graph expansion. An observed pair marks a
mass-consistent assignment and is no proof of common ancestry.

Predict at least ten H1 physical owners with a true-spacing
candidate-supported pair (P=.55), a W1 perfect-promotion
oracle below +.01 for a measured truth-directed pair (P=.85),
and no favorable switch on adverse exact V4/prior native pairs
(P=.75). Require positive right-minus-wrong direction and a
matched coverage oracle above .02 to prioritize production.

Earlier H1 adduct work scored retained and released fragments
as separate edges and found little exclusive support. It did
not require that both observed products refer to one neutral
fragment. Observe whether that stronger condition has coverage.
[H1 adduct audit](2026-11-25_iso-rag_h1-adduct-physics.md) ·
[Chloride CID standards](https://doi.org/10.1016/S1044-0305(01)00305-1) ·
[Sodium fragmentation](https://doi.org/10.1002/rcm.10133)

Forecast 6–35 CPU-s and .25–.9 GiB anon, floor 3 CPU-s
for one cache and acquisition projection. Two CPUs and 3 GiB
declared for file cache, no fits, GPU or H2.

### 2026-11-28 measured result

The prespecified carrier scan contained true-spacing products
supported by either candidate on 4/31 graph-readable H1
physical pairs, 12/169 NP500 physical and 12/215 W1 physical.
Native corresponding counts were 2/29, 1/38 and 1/82.
The stricter directional vote promoted neither W1 nor H1
and gave zero native NP500 promotions. On NP500 physical
it voted twice for truth and three times for the rival.
The matched physical right-minus-foreign contrast there was
−.0526 [−.1579,+.0526] across 38 owners. The signed right
minus wrong contrast was .0000 [−.0508,+.0508] across 59.
The lower peak alone gave signed +.2373 [.0172,.4428]
on the same NP500 subset. This permissive result does not
identify carrier branching, weakens to −.0526 under foreign
matching and comes from a family of four comparisons.
The partner shams also produced directional votes on NP500.

The single W1 loss with an observed pair was worth +.000248
under perfect promotion, unchanged under zero-transfer absence
stress because it was in the present stratum. Truth direction
and observed exact V4/prior residuals were zero. W1 and H1
had seven and one adverse exact native comparator overlaps.
The H1 frequency prediction failed, and the two ranking
predictions held, Brier .1292. Job 29939 measured 2.33 CPU-s
and .215 GiB anon with 2.85 GB including file cache. Output
is in `data/tmp/ideate_chem_20261128/carrier-product-pairs.parquet`
and `carrier-products.log`.

Failure locus: a second same-formula charge-carrier product
is rarely visible within these windows, and conditional on
visibility it does not produce a directional residual. The
result leaves a learned carrier-specific forward grammar
and chemically resolved cross-carrier standards open.
