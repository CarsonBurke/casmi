---
date: 2026-11-19
line: legacy
arm: fixed-background-for-centred-f0
status: legacy
result: pre-registration only: centred f0 over a fixed same-formula background bank, predicts +.005 to +.020 judge MRR over raw f0; planning measured: 123,690 frontier pairs, 395,889 fresh views, ~15 GPU-s; no centred read here
topics: forward-model, speed
parent: 2026-11-19 · Judge analog channel
moved_from: ABLATIONS.md line 14644 at b2b89c7b
---
### Fixed background for centred f0

**Prediction before request planning.** A fixed same-formula/adduct bank gives comparable donor spectra without depending on the candidate. Retain up to four independent registered background identities per cell, withhold every issued eval identity, its acquisition copy groups and known processed copies, and omit a candidate's own key without replacement. The bank is independent of the judge holdout. The frozen f0 upstream training exposure is inherited. I expect direct support on at least 25% of native-readable pairs and about 0.5–1.5M new graph/scan pairs. The minimum work is one pass over projected corpus/manifest IDs, selection within the needed formula/adduct cells and a deduplicated physical-pair join to the existing archives. Plan estimate .008 CPU-h and 0 GPU-s, with .002 CPU-h analytic minimum for those projected inputs and joins, 1.3 GiB anonymous peak and roughly .26 GiB minimum for the candidate/scan key tables and request buffers. This phase counts exact requests before GPU admission.

**Full planning outcome and frontier prediction.** Full inventory has 4,684,030 fresh physical pairs, 19,559 cached/control rows, 2,662 exact formula/adduct cells and 8,584 bank spectra. CPU was 9.64 s and anonymous peak 1.58 GiB. This would take about 175 GPU-s at the 145,260-view AOT package floor and more than 15 minutes of total device reservation at its measured throughput. The first operational read therefore requests centres for the serving top 25 W1-listed and top 25 released-c2 candidates per bag. Use the same bank with all PairTable rows retained in the judge. Prediction before frontier binding is 250k–400k fresh views, .008 CPU-h (minimum .003 for registered-key joins), 0 GPU-s and 1.0 GiB anon (minimum .20 GiB). Expect most native-ranked fronts to include at least one requested candidate with a direct centre.

**Frontier binding outcome and preparation prediction.** The serving frontier selects 123,690 pairs, with 395,889 fresh eligible graph/scan reads. Previously scored physical pairs are reused. The 3,655 unbound SIDs account for 15,064 fresh views and remain unread. Binding took 4.65 CPU-s and 1.19 GiB anon, with no GPU. Expect the shared preparation path to reuse the registered fragment bindings and one packed copy per distinct donor scan. Estimate .008 CPU-h, 0 GPU-s, 1.2 GiB anon. Minimum .002 CPU-h and .19 GiB for spatially sorted request vectors and the compact scan pack. Six native reads bind the package numerics.

**Packaged scoring prediction.** The shared preparation bound 93,224 graphs, 8,582 scans and six parity controls, yielding 941 chunks. It reused 1,068 packed acquisitions, consumed 3.98 CPU-s and .81 GiB anon. The GPU request is 395,895 graph/view reads less existing overlap. The AOT reference's measured medians applied to the prepared bucket counts give 12.97 GPU-s at chunk occupancy and roughly 11 GPU-s at the analytic packing minimum. Expect 13–25 s of device service and about 100–155 s elapsed, with host graph loading and cold pages the largest uncertainty. Estimate .038 CPU-h, 1.9 GiB peak anonymous and 1.4 GiB peak GPU memory. The host payload minimum is roughly .9 GiB for the package/runtime and live buffer/worker batch slots, and the model and static batch payload need roughly 1.1 GiB GPU. Admit a 205 s wall slice for startup and loader variance. The AOT scorer is required to avoid recompilation. Require six native controls with absolute median ≤ .01 and maximum ≤ .06, consistent with the matched AOT reference’s maximum of .05670, and zero unread submitted rows.

**Prediction before CPU publication and slot replay.** Expect direct centres for at least half of frontier rows, with a larger family-supported share. Preserve formula slots in the full W1 roster. Raw f0 and centred f0 reorder the same fully covered frontier rows, with W1 order breaking ties, and every query counts. Expect a positive paired gain for centred over raw f0 of around .005–.020 judge MRR from reducing far-rival offsets. W1 remains the adoption baseline. For publication and replay estimate .006 CPU-h total, 0 GPU-s and 1.0 GiB anonymous peak, against .002 CPU-h and .23 GiB minimum for the compact scalar joins, weighted rank counts and formula-family bootstrap.

**Prediction before bound-record eligibility check.** Read only the resident atom-feature and status columns for the 93,224 bound fragment rows. Expect fewer than 0.1% to fail the frozen trunk's atom, H, charge or status envelope. This check prevents an unsupported archive binding from aborting the AOT read. Estimate .001 CPU-h and .33 GiB anonymous peak, with minima .0004 CPU-h and .045 GiB of selected atom/status payload, and zero GPU.

**Scorer admission and eligibility.** All 93,224 bound graph rows passed the frozen trunk's status, atom-count, H and charge envelope. The selected-column check used 2.32 CPU-s and .088 GiB anon. Job 21840 is the packaged read. [Eligibility receipt](data/tmp/f0_centre_20261119/frontier/eligibility.json)

The background uses no issued truth spectra, and the family pseudo-prior is computed from candidate-only background scores across this fixed frontier. It uses the evaluated candidate roster without labels. The reported comparison is therefore a fixed-roster read. For a transfer claim, use an independently frozen catalogue prior before scoring a new roster.

**Reprice after backend qualification.** Job 21783 took 108 s at the queue wrapper for the 145,260-view matched panel, with a 5.68 GPU-s packing floor and maximum parity error 1.91e-6 nats/view. Build 21790 failed to publish and 21791 was skipped. Replacement build 21805 published the packages, but the 21806 read failed numerical parity with a .05670 peak error. This supersedes the earlier AOT admission estimate and .06 control gate. Job 21840 was held before it acquired the GPU. Require the published .006 maximum and a .001 median on all six archived controls, together with zero unread submitted rows.

The parity-passing optimized loader/Dynamo control 21834 took 46 s at the wrapper for the same panel and reproduced the reference within 1.91e-6 nats. Pricing the actual 93,224-graph frontier from its bucket medians and the maximum of graph and scan occupancy gives lower bounds of 448/377/120/57 batches and **15.17 GPU-s** before edge constraints. The earlier input-chunk count understated the packed batch count because the loader can split a chunk. Expect about 16–22 GPU-s of service. With a parity-qualified package across all four buckets, budget 85–145 s wall at 3.0 GiB scoped anon and 1.4 GiB device peak. The verified compile fallback uses the same GPU floor and has an estimated 120–340 s reservation depending on whether the new table extents cause cold first calls. These are extrapolations from the 145k-view panel. No centre read was charged against the rejected export.

**Frontier control and full-cache price.** Every fitted arm receives the same fixed W1/c2 selection bit, including the frontier-only baseline and the raw-plus-support control. Publication joins that bit to all PairTable keys before handling score availability. This preserves membership for a selected drawing whose f0 is unreadable. The initial fixed-slot replay already holds eligibility fixed between raw and centred arms. Full centres remain a one-time graph/adduct cache.

Before the full shape census, expect a 150–190 GPU-s graph/view packing minimum. Estimate .002 CPU-h and .65 GiB anon (minimum .0003 CPU-h and .12 GiB for projected IDs and joins), 0 GPU-s. Count each distinct requested graph and physical view once and apply f0fast's frozen bucket medians. This prices the full scope before fragment binding and edge constraints.

The full census contains 1,080,960 graphs. Across 24/40/64/96-atom buckets the
graph counts are 569,468 / 410,289 / 81,780 / 19,423 and the view counts are
2,597,111 / 1,758,400 / 269,197 / 59,322. The registered Dynamo medians give a
187.12 GPU-s minimum before edge constraints. The census used .79 CPU-s and
.332 GiB anon. A 900 s full reservation requires at least 5,205 views/s. The
rejected export's 43.29 s per 145,260 views would take about 23.3 min scoped
at the same view rate. The loader-only parity-passing 38.86 s path implies
about 20.9 min scoped by view count. Neither clears the threshold on its
measured rate. Reprice the full one-time cache using the qualified package's
measured occupancy and wall rate when all four shapes pass parity.
[Full shape census](data/tmp/f0_centre_20261119/full_price.json)

**Frontier admission on verified compile.** The first-bucket Dynamo package
21838 stopped on a thread-count guard. Proceed with the numerically qualified
compile backend used by 21834, at the same 15.17 GPU-s lower bound and roughly
16–22 GPU-s of service. The prepared graph/scan mix and possible cold shape
lowering support a 120–340 s wall estimate and a 390 s lease for the launched
scorer. Worker, package, and live buffers give a minimum near .9 GiB anon
and 1.1 GiB device. Expect up to .11 CPU-h, 3.0 GiB anon and 1.4 GiB device.
The compiled path changes only the scoring backend. Frontier and background
requests are fixed. Require the .001 median and .006 maximum parity gates.

**Frontier admission on verified compile.** The first-bucket Dynamo package
21838 stopped on a thread-count guard. Proceed with the numerically qualified
compile backend used by 21834, at the same 15.17 GPU-s lower bound and roughly
16–22 GPU-s of service. The prepared graph/scan mix and possible cold shape
lowering support a 120–340 s wall estimate and a 390 s lease for the launched
scorer. Worker, package, and live buffers give a minimum near .9 GiB anon
and 1.1 GiB device. Expect up to .11 CPU-h, 3.0 GiB anon and 1.4 GiB device.
The compiled path changes only the scoring backend. Frontier and background
requests are fixed. Require the .001 median and .006 maximum parity gates.
