---
date: 2026-12-11
line: discovery
arm: pricing-sensitivity
status: planned
result: unknown
topics: eval-protocol, writer, metric-key
code: scripts/discovery/pricing_sensitivity.py
---

## 2026-12-11 · Break-even deployment mixtures for the published writer pricing comparison

**Question.** [37708 and 37722](2026-12-11_discovery_free-pricing.md) report both-writer minus Direct +.000056 on the nominal .85 member / .15 masked refit 839 leave-library split with masked −.02118, 31 writer-only −.08310, and three such positives among 410 Enveda-held training owners. [Anchored writer](2026-12-11_discovery_anchored-writer.md) also found this source imbalance. [The loss ledger](2026-12-11_discovery_c3-survival.md) counted 32 exclusive answers on all 845, and [term attribution](2026-12-11_discovery_c3-margins.md) distinguished missing physical evidence from relative-maximum zeros. Which deployment library or answer-route distributions change the sign if conditional prices transfer exactly?

Records find located [slate controls](2026-12-11_v34_slate-controls.md) for observed library × mask counts, [transport bounds](2026-12-11_discovery_transport-bounds.md) for acquisition-cell linear constraints, [rank transport](2026-12-11_board_rank-transport.md) for unsupported mass, [system composition](2026-12-11_discovery_system-composition.md) for independent margins with unobserved association and [prior limits](2026-12-11_v34_prior-limits.md) for price sweeps. The latter sweeps choose prices in hindsight. Here fix every comparison to Both minus Direct from 37708. Reuse transport_bounds.solve for small constrained linear programs and rank_transport.contamination for unsupported mass. No new prediction, fitting, repricing, label, key, private evaluation, proposal or per-owner access.

### Registration

Use only SHA-authenticated aggregates 37708 e1f117d5 and slate controls c564e246. 37722 recorded counts in its document only. Pin the current 37722 section and check the stated denominators against 37708's signed train, held and purge counts and the writer-only counts against its named scopes. Do not claim an independent remeasurement. Replicate conditional comparisons on both 839 and 845 for family and library splits. Keep refit 839 leave-library as primary. Keep absent slots at zero under either arm. Aggregate transitions at top one, top 25, RR and gross gains and losses including unchanged owners. Derive disjoint NP and Enveda masked pools by writer-only, shared, remaining retained and missing. Split members by shared, other retained and missing. Keep acquisition-library totals as a separate view to avoid inferring a joint cell identity from marginal matches.

Compute exact affine break-even member/masked and writer-only fractions, conditional changes required on writer-only answers alone to offset the remaining masked loss, and the observed Enveda fraction of positives and effective number of supplying libraries. Show both NP/Enveda conditional mechanisms. At fixed masked, Enveda and writer-only marginals derive the sharp two-by-two Fréchet interval over latent association, keeping within-cell RR effects fixed. These are scenario weights over development response cells. They are not estimates of test composition. Separately vary the eight library shares retaining the source's measured role mix and vary the route shares keeping member/masked mass fixed. Give extrema over observed support unbounded and within factors 1.1 and 2 of starting shares, minimum total variation to erase the sign and fully adverse unsupported mass. Preserve uncertainty when a response cell is unknown. No optimization over policies. Do not infer that scarcity caused regression or that future role rates are visible. Exact arithmetic refers to affine or linear-program extrema over frozen measured means, without new sampling error estimates.

Predict the primary masked break-even fraction within .01 of .15, less than .01 total mass reallocation needed to erase the nominal sign, an ambiguous mixture at fixed Enveda and writer-only marginals, and persistent masked harm after making exclusive answers neutral. Expect fixing only those 31 needs at least +.05 versus Direct on them, and nonzero damage elsewhere including among already shared answers. Only the margin calculation and solver verification are new.

CPU only, two CPUs via cpujob. Unit fixtures cap 3G 29s, .45 CPU-s and .15 GiB import floor, 1–5 CPU-s (.0014 CPU-h) and .45 GiB RSS expected. Read cap 3G 28s. Floor .55 CPU-s and .18 GiB RSS to load NumPy/SciPy, check two signed aggregate JSON inputs and verify the two-by-two and bounded linear programs. Estimate 1–4 CPU-s (.0012 CPU-h), .46 GiB RSS, .35 GiB anonymous. Preserve a single aggregate report in data/tmp/discovery_pricing_sensitivity_20261211/ plus reproducible code. No shared indices.
