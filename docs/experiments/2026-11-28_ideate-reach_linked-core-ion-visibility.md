---
date: 2026-11-28
line: ideate-reach
arm: linked-core-ion-visibility
status: completed
result: "Intact shared-core ions co-occur in both selected scans on 10 of 30 true linked residual endpoints (12 with hydrogen/water sensitivity). Same-size mass-paired edge counts favor real core masses 5/28 vs 1/28 controls. Oracle-only specialist indication."
topics: analogs, generation, c3-absent-truth, forward-model
scratch: data/tmp/ideate_reach_20261128
---

## 2026-11-28 · Prediction before the read

The [unknown-series audit](2026-11-28_ideate-reach_unknown-series-sharing.md) has
copy-closed spectral links to true shared half-cores, and the [blind core
menus](2026-11-28_ideate-reach_partnered-core-offers.md) do not supply them. The
[older single-spectrum oracle](2026-11-12_legacy_decode-design-spectrum-read-parts-assembly-for-non-database.md)
finds a strict core ion on about .11 of its separate panel. A credible bivariate
signal could permit direct jointly conditioned hypotheses if the intact core
is actually visible in both acquisitions, especially after selecting a real
structural edge. It could also be similarity carried entirely by smaller pieces.

Reuse the blind spectral edge and peak-row freeze. Restrict to both-missing held
pairs with a true shared archived half-core for a mechanism-only audit. Cap
masses at the smaller precursor minus 1.6 Da and keep positive finite peaks
above 1% of scan base. Cap the known shared core's single open site with H,
measure its hypothesized intact ion under the selected same monomer adduct,
and require a centroid in both spectra within 10 ppm or 3 mDa. Secondary
nested windows allow ±1 H, then water loss. A same-cardinality comparison
uses nonshared one-port truth cores on either endpoint matched within 3%
neutral mass, excluding nearly equal masses. The selected correct core,
foil and chosen probes are evaluation-only. These centroids are compatibility
checks, with no exact chemistry or ranking credit.

Predict 3–10 distinct residual endpoints with strict co-observed core ions,
and higher visibility under the hydrogen/water branch. The strict bridge
fails as a standalone broad mechanism if fewer than eight endpoints
or no matched real-versus-control excess can be shown. A partial-fragment
subgraph explanation may still work under this rule's failure.
Forecast 5–20 CPU-s (floor 3), .7–1.2 GiB anon, one CPU and 2.5 GiB cap with
90s attempt. Zero GPU and no fits.

### Co-observation result

The 29 true shared-half-core edges span 30 endpoints. Both signed scans contain
the intact-mass ion on selected edges touching 10 endpoints. The ±1 H
sensitivity retains the same 10, and adding water-loss hypotheses raises it
to 12. Among 28 edges with cardinality-matched nonshared masses, five have
a strict jointly visible true mass and one has a jointly visible control mass.
The five-versus-one contrast is descriptive because edges share components
and there are only six discordances.

The strict count lands on the upper prediction boundary. The broader H/water
branch adds two, entirely from the extra water hypotheses. The result
passes the weak mechanism screen on this panel. Even if a new blind route
recovered every strictly visible endpoint at mean RR .50, its board scenario
is +.0049–.0066. True-core mass was supplied, so graph identification and
completion still need their own gates. The remaining 20 endpoints still motivate
a model of smaller shared pieces. CPU 29887 used 4.86 scoped CPU-s and .72 GB
sampled anon. [Receipt](../../data/tmp/ideate_reach_20261128/core-ion-visibility.json)
