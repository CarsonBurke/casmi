---
date: 2026-11-20
line: legacy
arm: fixed-background-f0-work-reduction
status: legacy
result: f0 work reduction closed: exact graph/acquisition grouping removes only 8.94% of the remaining 4,288,141 views (about 165.67 -> 157.44 GPU-s bound); representative proxies fail the .006-nat gate (max 5.2 nats); noise binning saves 26 peaks
topics: speed, forward-model
parent: Centred-f0 fixed lookup packages
moved_from: ABLATIONS.md line 15333 at b2b89c7b
---
### Fixed-background f0 work reduction

**CPU audit prediction.** Retain the exact frozen f0 item distribution and per-peak noise/matching. Reuse all four documented keyed ledgers. The completed frontier should remove about .396M of the original 4.684M fresh views. Exact condition reuse should remove fewer than 5% of the remaining emission evaluations because precursor m/z, CE and source/instrument fields all enter F. Test deterministic one-representative proxies within exact conditions, same-library/domain/adduct with 10 eV CE buckets, and whole formula/adduct groups against the exact cached frontier centres. Retain the same family shrinkage. Expect the broad proxy to fail the .006-nat maximum gate. Estimate .004 CPU-h and 1.2 GiB scope anon (minimum .001 CPU-h and .31 GiB for projected key/condition joins and grouped reductions), 0 GPU. Use prepared bank inputs and cached scores only. Packing floors use graph and view lower bounds before matching edges.

The first audit invocation stopped at an import-time aggregation syntax error. The corrected CPU replay retains the original forecast and does not queue any GPU work.

**Prediction before bounded peak census.** At fixed acquisition and exact m/z,
f0 mixes item density with uniform noise using a noise logit t. The derivative
of log density in t is posterior noise probability minus sigmoid(t), hence
has magnitude at most one. Merge peaks only at exactly the same acquisition
signature and m/z, within .003 nats of noise-logit bin width. The original
normalised weights carry over, so the error of any donor mean is bounded by
.003 nats plus numerical rounding. Expect <1% fewer peak observations
because bank rows already exclude copies. Count this on the 21840 compact
pack using its precomputed noise. CPU estimate .003 CPU-h (minimum .001),
.61 GiB anon (minimum .12 GiB for loaded arrays and sort), 0 GPU.

The cached noise tensor retained its gradient flag. Detach before NumPy
conversion and retain the formula key in every peak group. The corrected
read keeps the same CPU forecast and has no model-execution path.

**Likelihood and census outcome.** The concrete f0 reduction is linear in the
saved per-scan sqrt-intensity weights after the peak log densities are
computed. The emission/item softmax, its precursor-dependent support and
mass term depend on the exact acquisition. The noise logit depends on the
peak's intensity, rank, isotope neighbours, peak count and acquisition.
A histogram of rebinned masses changes Gaussian distances and can cross the
hard match threshold. Exact pooling can share emission across identical
acquisitions and retain the original weighted (m/z, noise-logit) observations.
It cannot merge different CE/precursor conditions into a mean emission or
recompute peak features on a pooled spectrum.

The four keyed archives cover the initial 19,559 cached/control rows plus
395,889 additional physical reads from 21840. The remaining inventory
is 4,288,141 views over 990,622 graphs before full fragment binding.
The 24/40/64/96-atom view counts are 2,368,000 / 1,613,725 / 251,185 /
55,231, and the graph counts are 519,589 / 376,788 / 76,174 / 18,071.
There are 3,904,753 exact graph/acquisition emission groups, 8.94% fewer
than the remaining physical reads. This is more reuse than the forecast
of <5%. At the 21840 bucket medians, the graph/view occupancy lower bound
falls from 165.67 GPU-s to an optimistic 157.44 GPU-s if view work scales
with these groups. The graph-only lower bound is 154.92 GPU-s in the same
shapes. Physical peak matching and reduction still apply. The cache and
proxy census used 3.43 CPU-s and 1.06 GiB scope anon, with no GPU.

Replacing a group with its lowest-ID readable representative failed the
.006-nat centre gate on 44,945 exact-condition cells, 85,459 cells with
10-eV CE bucketing, and 115,334 cells with formula/adduct-only grouping
out of 129,640 supported frontier cells. Maximum errors were 5.203, 5.203,
and 5.613 nats per view. These compare against the same frozen, shrunk
arithmetic centres. The rigorous noise-only bound applies to exact
formula/condition/m/z groups. The 21840 bank has 667,216 observed peaks
over 8,576 bank scans with cached noise. Exact grouping leaves 667,197
observations. With noise binning it leaves 667,190, saving just 26 in
total. Maximum logit spread gives a .002516-nat bound in exact arithmetic,
before implementation rounding. This is a certified bound for these saved
inputs. It does not add a material work reduction. The bound census used
1.23 CPU-s and .477 GiB anon, with no GPU.

Reuse the exact keyed scalar cache if the fitted gate authorizes the full
pass. The observed occupancy leaves little room for the histogram proposal
within the current layout. [Cache and occupancy audit](data/tmp/f0_centre_20261119/aggregate_audit.json) ·
[Bounded peak audit](data/tmp/f0_centre_20261119/aggregate_peak_bound.json)
