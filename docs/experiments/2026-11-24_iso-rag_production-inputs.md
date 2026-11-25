---
date: 2026-11-24
line: iso-rag
arm: production-inputs
status: completed
result: "Signed 20,658 strict fit, 2,750 W1, 975 np500, 308 H1 and 685/738 clean-z native bags. W1 inherited-copy audit flags nine source queries, three with scored-scan witnesses."
topics: library-matching, analogs, eval-protocol, compute-infra
scratch: data/tmp/iso_rag_20261124
---

## Native sidecar production inputs

The [C1 opportunity audit](2026-11-24_iso-rag_c1-reference-coverage.md)
and [carrier-aware read](2026-11-24_iso-rag_c1-cross-adduct-opportunity.md)
establish an upper bound on independent truth-reference opportunities.
This run chooses actual donor slots from spectra alone. Candidate
identities enter only in the projected pair features, after retrieval.
Identical physical spectra in present and ABSENT bags must bind the
same physical references.

Predict native binding on all 20,658 strict fit, 2,750 W1, 975 np500-k128
and 308 H1-k128 bags. Expect blind fit support on at least 95% of bags
and an exact eligible truth-reference bit on fewer than 8% of the
truth-present fit bags. Keep the independent selection/calibration
reserve out of all fit donors. Apply physical copy closure and report
any newly discovered acquisitions in the frozen backbone's fit
population by protected cohort. A verified inherited acquisition
cannot be repaired by masking its downstream donor.

Clean-z uses the [sealed Omni-NP read](2026-11-24_omni-np_fixed-panels.md)
and the signed C3 acquisition quarantine. Predict 685 of 738 queries
have an unchanged native peak roster and candidate/geometry support
without the inserted truth. Keep all 738 in the denominator; 50 have no
native bucket, and three archived native bags included a quarantined
scan. Emit a signed scoreable subset with true-key rows excluded and
no legacy Kin2 evidence. Its analogs remain exact-library-free, as do
np500 and H1. W1 independent references use the registered inference
allowlist and calibrated carrier/adduct compatibility.

### CPU staging declarations

- Strict fit staging. Floor one indexed search per blinded native
  acquisition bag, one signed input verification, and containment
  comparisons for prospective references. Expected .42–.55 CPU-h,
  floor .38–.46, 3.7–4.3 GiB anon, 7 GiB cap including file pages,
  four CPUs and 12 min command limit. Bound copy replay by the
  registered precursor windows. Uses no learned checkpoints.
- W1 input staging. Floor about 6.4 GiB of source verification and
  measured precursor windows over the independently admitted
  reference lane. Limit to 2 million direct comparisons and 80
  million copy windows. Estimated .015–.12 CPU-h and 2.0–3.5 GiB
  anon, four CPUs, 6 GiB cap and 8 min command limit.
- np500 and H1 input staging. Floor one signed raw library
  payload pass (about 3.5 GiB) and a cached native donor-identity
  join. Estimated .004–.02 CPU-h per panel, 1–1.7 GiB anon, two
  CPUs, 3 GiB cap and 120 s command limit.
- Clean-z input staging. Floor one read of the native candidate
  manifests and score tables (about 100 MB) and up to 87,680
  candidate exact-key lookups before dedup. Expected .12–.65 CPU-h
  including key cache misses, with .08 CPU-h cached work, 1.8–2.6 GiB
  anon, four CPUs, 5 GiB cap and 12 min command limit. Uses existing
  native graph/spectral/count arrays through read-only metadata views.

All stages use cpujob with zero VRAM. Record the separate feature
matrix budget once real bound roster sizes are available.

## Fit drawing preflight rerun

Stopped the initial strict fit input read (25330) after discovering
that the base spelling ledger omits high native candidate rows. The
corrected preflight resolves all 285,053 distinct native drawing rows
from the signed spelling, kmine pool and appended edit ledgers.
Validate their physical bindings before the indexed spectral search.
Keep the same donor policy, 7 GiB cap and 12 min command limit. The
metadata join adds a projected file read and common cache lookups.

## W1 retrieval window count and bounded scoring

The original W1 reader stopped at the configured 2 million-window
threshold while counting same-collection pairs it would later reject
(job 25340, 1.28 GiB anon, 1.56 GiB inclusive). Count the truly
independent same-adduct and carrier-shifted windows by sorted
per-collection bounds and union the prospective reference rows.
No peak comparisons or pair-row expansion in this read. The exact
counts set the corrected production cap. Predict .003–.018 CPU-h,
floor .003, 1.1–1.6 GiB anon and 4 GiB inclusive, two CPUs, 90 s
limit, zero VRAM. Production compacts exact top-four corrected
keys across bounded 131,072-pair chunks after copy qualification.

Job 25354 counted 2,414,563 independent direct/carrier windows,
554,656 prospective reference rows and 50,043,756 raw copy windows
without expanding any pair rows. Cached analogs bring the similarity
upper bound to 2,483,130 pairs. Run the streamed scoring path with
2.5 million pair and 51 million raw copy-window ceilings. Extra
carrier-only containment is bounded by the 2.5 million pair arm,
so the combined copy-work upper bound is about 52.46 million.
Based on the measured geometry pass (2.92 CPU-s, 1.28 GiB anon) and
48.71 million-window prior replay, predict .025–.12 CPU-h including
entropy similarity scoring. Declare 6 GiB inclusive, four CPU slots,
8 min command limit, zero VRAM. The exact peak work uses each
prospective pair once and consumes no more than 131,072 pairs per
resident scoring chunk.

## Completed native input lanes

The np500 input job 25339 bound 975 bags and 83,678 candidates. H1
job 25341 bound 308 bags, 38,540 candidates and 1,232 donor slots.
Both use the signed analogue hits on exactly the native physical
query acquisitions. Independent identity is disabled in both lanes.

Clean-z job 25325 staged seven native views with 68,104 metric-key
candidate rows for 685/738 bags (171/204 z_np and 514/534 z_other).
The scorer denominator records 49 queries lacking a native bucket,
three with changed acquisition arrays and one without spectra.
The staging code excludes specifically inserted truth rows by their
negative isomer row IDs. Any catalogue candidate enters through
blind Omni-NP nomination. All 685 scoreable bags have four guarded
physical donors. This preflight used 152.55 CPU-s, 2.88 GiB peak
anonymous and 4.75 GiB inclusive. The additional signed graph/row
and corrected-drawing joins raised the anon peak above the forecast.

The frozen W1 union roster retains its registered nomination
protocol. The new donor evidence uses physical acquisitions.
Clean-z is nominated by the independently sealed Omni-NP channel.
The feature builders read no IsoFormer score or checkpoint.

## Fit reference and inherited-copy read

Job 25344 bound 82,616 candidate-blind donor slots across 20,654 of
20,658 native fit bags. Its exact lane used compatible same-adduct
acquisitions. The 1,229 truth-present bags with an independent exact
reference are 8.51% of 14,444, above the predicted 8% ceiling.
Fit and held copy replay counted 48,115,861 and 30,695,950 precursor
windows and yielded 1,217 and 60 positive containment witnesses.
Three fit scans and their three Stage 3 bags were excluded. Those
scans also entered the inherited Omni-NP fit. The run used 1,847.14
CPU-s (.513 CPU-h), 3.23 GiB anon and 6.65 GiB inclusive.

The new containment witnesses project onto 14 frozen backbone
acquisitions in W1-linked components and 14 in reserve-linked
components. All 39 witnessed reserve scans were already quarantined
from both independent lanes. The W1 source-level component screen
implicates nine public query IDs: 229, 285, 388, 390, 1052, 1131,
1278, 1488 and 1939. Three measured W1 scoring acquisitions are
directly implicated (285, 1278 and 1488). The scoped replay returned
zero positives for np500, clean-z, and the native and original H1
acquisition views. The backbone exposure and downstream fit-bag
veto are recorded separately.

## W1 signed graph representatives

Job 25358 completed the streamed retrieval and stopped on a
candidate spelling ambiguity after 75.95 CPU-s, 1.51 GiB anon and
4.38 GiB inclusive. The native graph builder coalesced 34 pairs
of source spellings with identical stereo-free drawings. Preflight
the signed representative mapping before retrieval and repeat the
unchanged 2.5 million measurement and 51 million raw replay bounds.
Reuse four CPUs, 6 GiB inclusive and zero VRAM. The observed read
narrows the compute forecast to .019–.035 CPU-h and a 130 s limit.

Job 25383 sealed all 2,750 W1 bags, 351,632 candidate rows and
10,917 donor slots, including 1,686 exact-eligible slots. The
streaming pass measured 2,475,069 physical pairs and replayed
1,963 positive containment witnesses, including seven carrier
pairs outside the raw precursor window. It used 67.49 CPU-s,
1.41 GiB anon and 4.70 GiB inclusive.

## Signed inherited exposure flags

Bind the discovered held-copy witnesses back to the exact physical
acquisitions and both sealed role manifests. Predict that all 39
linked reserve acquisitions are already excluded. Issue all 2,750
W1 query rows with independent flags for a scored-scan witness and a
source-level witness. Predict 3 and 9 flags, respectively. The strict
W1 denominator stays 2,750; conservatively withhold all nine rows
from exposure-qualified model scoring.

The work floor is signed native and reserved metadata reads and a
60-witness physical join, estimated at .001 CPU-h. Declare .001–.003
CPU-h, .45–.85 GiB anon, 2 GiB inclusive, two CPUs and 35 s, zero VRAM.

Job 25389 verified all 2,750 denominator rows, nine source-level
flags and three scored-acquisition flags. All 39 reserve acquisitions
were already outside both issued lanes. The hashed quarantine
`fit-impact/w1-query-flags.parquet` and detailed witness ledger
retain physical source and fit identities. The read used 0.24 CPU-s,
0.19 GiB anon and 0.42 GiB inclusive.
