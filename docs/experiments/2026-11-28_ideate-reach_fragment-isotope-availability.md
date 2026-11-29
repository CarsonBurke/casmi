---
date: 2026-11-28
line: ideate-reach
arm: fragment-isotope-availability
status: completed
result: "30 routed z_np residuals have a fragment M+1 anchor (foreign 32), 11 have co-observed precursor support, and zero anchors differentiate candidate carbon counts for the same monoisotopic mass."
topics: c3-absent-truth, forward-model, spectrum-density
scratch: data/tmp/ideate_reach_20261128
---

## 2026-11-28 · Predictions before residual read

[W1/H1 isotope assignment](2026-11-28_ideate-system_isotope-assignment-contrast.md)
found only one divergent natural M+1 assignment per panel in stored finalists.
[W1/H1 eligibility](2026-11-28_ideate-system_fragment-isotope-eligibility.md)
found abundant spacing. The [clean-z formula study](2026-11-25_c3-iterate_formula-isotopes.md)
had +2/204 z_np at five after fitting several extra isotope features.
Probe a different objective and cohort: can the product-ion envelope add
a local elemental-count constraint before any z_np residual graph has been
offered exactly?

Use the frozen same-formula K4 rivals and matched high-resolution native
protonated acquisitions, keeping the 131 routed and absent-by-V5/MSG queries.
Count M+1 spacing at 1.003355 Da versus ±.027 and ±.039 sidebands with the
existing 3 mDa, intensity ratio .005–.80 and anchor ≥5% base rules. Use
only anchors ≥30 Da and >3 Da below the precursor. A same-scan precursor
M+1 offers a check that isotope transmission exists but cannot recover
the actual isolation window. At each fragment anchor mass, use all cached
0–3-cut protonated fragment formula origins within 5 ppm / 1 mDa with
±3 H. Ask whether the truth and a frozen rival both explain the mass and
their possible carbon counts are disjoint by at least two. Report raw
spacing, the narrower carbon-ambiguity opportunity, and same-scan
precursor support. Repeat on foreign spectra and nominal sidebands.
This is an optimistic opportunity test and enters labelled truth only
after centroid matches are fixed. It does not estimate abundance or gain.

Predict at least 25 of the 131 have at least one right fragment-spaced
anchor and at most five have any right isotope-spaced anchor with divergent
carbon assignments. Kill this standalone carbon constraint if fewer than
20 queries have a mass-ambiguous observed fragment envelope and no excess
over the two controls at that filtered coverage. The broad symbolic
mechanism would need .50 net RR on 20/204 for +.0098–.0132. Prior P(+.01)=4%.
Require a separate mass-conditioned isotope likelihood assay before crediting
the direction. No GPU or fit. Forecast 4–20 CPU-s, floor ~3 to project 200
native views and cached formula origins. One CPU, 2.5 GiB cap, 75s, ≤1.4 GiB anon.

### 2026-11-28 · Result

The 100 matched scans represent 80 of the 131 queries. Right spectra have
30 bags with fragment M+1 spacing, 11 with a same-scan precursor M+1 as
well. Foreign spectra give 32 and 12. Sidebands span 9–14 right and 8–14
foreign bags. All 368 candidate drawings resolve. None of the right or
foreign anchors or sidebands supports the divergent carbon assignment,
so the observed additional geometry has zero coverage. Both forecasts
hit and the 20-query gate fails. This does not establish how often a
future open proposal could make a different elemental assignment or how
isotope envelopes behave with unmeasured isolation settings.

CPU 29906 used 5.03 CPU-s and .655 GiB anon. Registered receipt:
`fragment-isotope-availability.json`.

Failure locus: inputs
