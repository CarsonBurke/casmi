---
date: 2026-11-25
line: iso-rag
arm: wide-donor-materialize
status: completed
result: "R25/W4 adds 433,664 measured fit slots over 20,654/20,658 fit bags, W1 adds 56,847 in 2,711/2,749 candidate-bearing bags and held adds 29,877 in 1,423/1,432. All R4 arrays are bit-exact. Three fit exclusions and zero issued held witness overlaps; wider W1 quarantine 14 source and five scored qids."
topics: library-matching, analogs, eval-protocol, kaggle-serving
---

## 2026-11-25: complete wide-reference packs

Extend the [matched H1, np500 and clean-z build](2026-11-25_iso-rag_wide-donor-sidecar.md)
to W1, strict fit and the independent held lanes. The worktree
already contains main 263d165f. Keep the inherited official R4
packs and use a new scratch root. The new sidecars use 25 donor
slots and four peak slots. No checkpoint fit or rank read enters
this comparison. W1 and held should preserve their physical donor
prefixes. A wider fit donor pool can reveal additional copy
witnesses. Verify native fit exclusions again and measure changes
to the prefix before offering a matched-width fit gate.

- W1 repeats the bounded guard with the same signed prospective
  pool as [job 25383](2026-11-24_iso-rag_production-inputs.md#w1-signed-graph-representatives).
  Compare all four aligned slots with the R4 pack. Expect tail
  coverage on at least 95% of 2,749 candidate-bearing bags. Use
  2.5 million measurement and 51 million raw-copy window limits.
  Forecast 65–120 CPU-s, floor about 53 for those two passes and
  .6 GB of output arrays, 1.6–2.6 GB anon and 7 GB inclusive.
  Four CPUs, 160 s command limit, zero VRAM.
- Held uses one active pivot per owner and the same guarded fit
  and lane ancestry as [the signed held packs](2026-11-24_iso-rag_held-native.md).
  Retain 358/358 independent owners and two twins per owner.
  Expect equal R4 prefixes and no exact-key slots. Forecast
  85–175 CPU-s, floor 65 for reading the reference index, digest
  and feature assembly, at most 2.5 GB anon and 7 GB inclusive.
  Four CPUs, 160 s and zero VRAM. Separately compare its scoped
  copy certificates with the new fit replay before fitting.
- Fit reuses the signed Flash index, native spectra and diagrams,
  and uses one search at depth 50 per pivot. It copy-replays the
  final prospective pool across fit and the registered holdouts
  before truncating to 25. The R4 assignment uses the original
  depth-24 eight-slot shortlist within this same search. Forecast
  .51–1.25 CPU-h, floor about .45 CPU-h for native reads, index
  probe and the streamed audit over the wider reference roster.
  Grow the registered replay ceiling to 180 million raw copy
  windows. Four CPUs, 24 min, 4.2 GB peak anon prediction,
  9 GB inclusive and zero VRAM. The replay then signs the updated
  fit exclusion list and W1/held owner impact.
- Fit pair output alone costs 1.465 GB at 861,758 candidate rows,
  25 slots and 17 float32 fields. The pack floor is .023 CPU-h
  from the prior R4 production read and one sequential pair write.
  Forecast .025–.09 CPU-h, 4–5.5 GB anon and 10 GB inclusive,
  four CPUs, 8 min, zero VRAM. Read the stored peaks and shared
  fingerprints. Compare the matched spectral/structural prefix
  after the wider exclusion proof is issued.

### W1 and independent held receipts

Job 25955 assembled all 2,750 W1 bags and 351,632 candidates.
It found the same 1,963 copy witnesses and 1,686 exact-eligible
slots as the four-donor arm. The candidate-bearing bag coverage
is 2,711/2,749 with a measured tail, 56,847 additional measured
donor slots. All four-donor arrays and all peak records are
bit-exact. The 633,072,182-byte sidecar required 76.78 CPU-s in
guarded retrieval and 25.90 CPU-s in feature packing. The lease
peaked at 1.74 GB anon and 4.76 GB inclusive.

Job 25956 retrieved and packed 1,432 bags for 716 held owners.
All four-donor arrays and peak records are bit-exact, with
29,877 additional measured donor slots in 1,423 bags. Both
358-owner lanes retain their original provenance and zero exact
bits. Broad search ran in 149.83 CPU-s and packing in 11.69
CPU-s. The lease peaked at 3.01 GB anon and 5.39 GB inclusive.
Its sidecar contains 161,721,765 array bytes. The independently
qualified original fit lineage still binds these held arrays
pending the new fit impact check.
[W1 and held prefix receipt](../../data/tmp/iso_rag_20261125/wide-donors/w1-held-prefix-check.json)

### Fit replay bound correction

Job 25957 finished the wide retrieval and exceeded the registered
cap at geometry count, before pair evaluation or fit sidecar
publication. It measured 125,212,451 native-to-reference and
63,154,891 held-to-fit windows, 188,367,342 total. Rerun on the
same signed source at that exact window bound. The first attempt
used 1,964.16 CPU-s with 3.24 GB anon and 7.92 GB inclusive,
which sets the wide retrieval floor. Expect .57–.95 CPU-h including
the bounded copy evaluation. Keep four CPUs, zero VRAM, 9 GB
inclusive and the 24 min command limit. The final fit impact uses
the new signed output and only reads the metadata and witnesses,
under 5 CPU-s and .8 GB anon.

Check structural identity in the new tail after freezing the packs.
Join certified donor keys to sealed evaluation truth keys then
count exact-identity roster hits by lane and W1 class. Predict
zero tail identities in the three guarded library-free lanes.
W1 permits an independent exact prefix. The tail authorization
mask alone cannot establish pure analog status. This metadata
join costs under 1 CPU-s and .2 GB anon.

The tail adds zero structural truth-key identities on W1,
H1, np500 and clean-z. W1 has 501 structural truth-key matches,
all authorized in its aligned prefix. No measured direct
structural identity entered the wider analog tail on these panels.
[Truth-key audit](../../data/tmp/iso_rag_20261125/wide-donors/truth-key-tail-audit.json)

Fit verification compares all prefix array rows in 8,192-row
chunks. It also projects held donors through the union of the
original reference and newly measured fit-copy components.
Predict exact fit prefix parity and zero linked held donors.
The audit reads roughly 350 MB of aligned and prefix data
and maps the full strided donor arrays. Forecast 4–15 CPU-s,
floor 3 CPU-s for array comparisons and copy closure, 1.2 GB
anon and 5 GB inclusive, two CPUs, 80 s and zero VRAM.

The first verification pass (26001) stopped at the shared
script import because its file lives under data/. Rerun the
same audit with the worktree on the module path.


## Completed strict fit and broader copy qualification

Job 25986 evaluated exactly 188,367,342 eligible copy
windows. It retained 516,350 guarded slots across 20,654
of 20,658 fit bags, with the same 82,616 four-slot rows
and three excluded fit bags as the original control.
It found 2,943 native-fit copy witnesses and 146 held
witnesses. The two 358-owner held lanes have zero issued
copy witnesses. The replay used 1,575.63 CPU-s, 3.30 GB
peak anon and 8.55 GB inclusive.

The W1 source quarantine grows from nine to 14 owners.
The additional qids are 179, 1208, 1781, 2215 and 2603.
Qids 1208 and 2603 contain newly implicated scored scans,
bringing the scored flags to five. Use the new source-level
mask for both arms of a width gate, retaining 2,736 of the
full 2,750 W1 denominator for exposure-qualified comparison.
Use the same three signed fit exclusions for both arms.
[W1 query flags](../../data/tmp/iso_rag_20261125/wide-donors/fit-impact/w1-query-flags.parquet)

Fit pack job 26000 sealed 861,758 candidate rows, 1,420,494
sparse peak positions and 433,664 measured tail entries.
Its 1,639,502,120 array bytes took 45.99 CPU-s to assemble and
9.27 GB inclusive at peak, with 2.88 GB scoped anon. Verification
26007 confirmed exact parity for every narrowed array and no
held donor reference linked to the wider copy veto, including
transitive links through the combined fit and selection
witnesses. It used four wall seconds and .77 GB peak anon.
The signed fit, W1, held, np500, H1 and clean-z arrays are
ready for the matched-width rank and calibration gates.
[Fit parity and copy receipt](../../data/tmp/iso_rag_20261125/wide-donors/fit-prefix-check.json) · [Audit driver](../../data/tmp/iso_rag_20261125/wide-donors/verify-fit.py)
