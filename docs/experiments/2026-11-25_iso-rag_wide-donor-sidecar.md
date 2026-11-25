---
date: 2026-11-25
line: iso-rag
arm: wide-donor-sidecar
status: completed
result: "Live H1 R25/W4 adds 2,288 measured donor slots in 130/154 queries. Every aligned prefix and peak array is bit-exact on matched live H1, offline H1 (308 bags), np500 (975) and clean-z (685). 173 integration tests plus 48 exact-prefix rerun tests passed."
topics: library-matching, analogs, eval-protocol, kaggle-serving
---

## 2026-11-25: wide-donor-sidecar predictions

The [Stage 3 readout record](2026-11-25_gemini_isoformer-stage3-libv2.md)
motivates giving the candidate-conditioned donor readout more
spectral neighbors. Compare R=25, W=4 against the qualified
[R=4 H1 build](2026-11-25_iso-rag_live-shifted-donor-serving.md) on the
same frozen Flash-Entropy results, raw scans, 154 queries and
19,703 nominated candidate rows. Predict a byte-exact prefix
for the four aligned donors and every peak array, no exact-key
flags in the tail, and additional measured analogs for most
eligible bags. The archived search has 25 rows per query before
copy and alias screening, so it may underfill. Live opt-in
search returns 64 prospective rows in the same pass and
reproduces the incumbent’s separate per-scan and bag cuts.

Fixtures verify v1 compatibility, signed v2 shape and mask,
checkpoint and archive gates, and that a tail changes only the
candidate-conditioned analog readout. The H1 profile checks
the data path, coverage, and cost. Neither read estimates
trained R25 rank lift. That requires a new fit and a matched
pure-analog evaluation with one common screened donor pool.

H1 packing forecast 20–45 CPU-s, about 12 CPU-s lower bound
for copy screening, native bindings and candidate pairs,
1.9–2.5 GB anon and 4.5 GB inclusive. R25 pays for about
33 MB of float32 pairs and no new peak arrays. Test forecast
32–85 CPU-s, about 20 CPU-s floor for imports, checkpoint
loads and physical fixtures, 1–2.5 GB anon. Both through
cpujob with 2 CPUs, zero VRAM, 5G and a 120 s lease each.

### Offline eval projection check

Build and pack the complete certified H1 and np500 eval lanes
at 25/4. Confirm every bag, candidate, and selected acquisition
remains signed, and every usable legacy prefix has the same
physical donor, rank and exact authorization. Forecast 15–65 CPU-s
per lane, floor 8 CPU-s for file bindings and pairs, 0.8–1.9 GB
anon and 5 GB inclusive, two CPUs, 130 s, zero VRAM. Also build
the seven clean-z input ledgers without duplicating their packed
geometry. The guarded deep ledger must match all 685 active
acquisition lists and retain the original four selected rows.
Forecast 110–200 CPU-s against a 90 CPU-s graph and receipt floor,
2.9–3.5 GB anon, 6 GB inclusive, two CPUs, 180 s, zero VRAM.


### Main integration check

Main 263d165f independently added the tensor `donor_valid`
support to the candidate readout. Reuse that readout and
project the signed physical `donor_present` array into its
tensor mask. Re-run the edited model, sidecar, archive,
offline donor and frozen overlay fixtures. Forecast 40–95
CPU-s with a 28 CPU-s import and subprocess floor, 1.3–1.6 GB
anon, 3.5 GB inclusive, two CPUs, 90 s and zero VRAM.

Clean-z job 25926 started filling a cold worktree-local metric-key
cache despite the already populated repository store. Cancel that
attempt and use the shared existing cache for the same forecast
and command limit. This retry reuses chemistry computed at source.

The H1 archived four-donor pack predates explicit handling
for empty candidate bags. Bag 163 has no candidates, but
the old pack included 18 scans and 104 sparse peak positions
for it. All common physical peak arrays were equal. Re-pack
a current R4 control using the same signed H1 inputs and
packing path as R25 to test every array including the treated
empty bag. Predicted 6–16 CPU-s, floor 4 CPU-s for native
checks and feature assembly, 0.65–1.2 GB anon and 4 GB
inclusive, two CPUs, 50 s and zero VRAM.

Pack the seven compatible clean-z lanes and compare every
four-donor prefix and peak array to its archived control.
Predict 16–115 CPU-s with a 12 CPU-s native-read and pair
floor, 1.3–2.9 GB anon and 6 GB inclusive, two CPUs, 180 s
and zero VRAM. Reuse the shared metric-key and fingerprint
stores. The seven views share the signed source geometry.

Check exact-prefix readout after restricting its encoder and
pool to aligned slots. At K=128 this avoids 2,688 masked
candidate–donor entries per query with R=25. Repeat the
model, bundle and serving fixtures. Expected 7–25 CPU-s,
floor 6 CPU-s for imports and fixture projections, 0.8–1.3 GB
anon, 3 GB inclusive, two CPUs, 50 s and zero VRAM.

H1 control job 25944 stopped before feature assembly because
the copied specification still had relative native store paths.
Resolve both the table and store paths against the original
specification and repeat under the same declaration.


## 2026-11-25: wide donor results

Live job 25918 screened 3,466 prospective public acquisitions,
vetoed 818, and retained 2,831 donor slots across 144 of 154
queries. It added 2,288 measured tail slots in 130 queries.
All 19,703 candidate rows, 58,804 valid alignment slots, 14,038
shifted entries in 115 bags, and every aligned prefix array
match the four-donor control bit for bit. The signed H1 pack
contains 36,797,113 bytes of arrays. The producer took 2.46 s
inside the qualified path and peaked at .85 GB anon and 2.75 GB
inclusive over the lease. Both arms use the same archived K25
search ledger, so the actual live K64 opportunity can differ.
[Live profile](../../data/tmp/iso_rag_20261125/wide-donors/profile.json)

| Offline panel | Bags | Candidates | Extra measured donor slots | Bags with measured tail |
| --- | ---: | ---: | ---: | ---: |
| H1 | 308 | 38,540 | 6,444 | 307 |
| np500 | 975 | 83,678 | 20,410 | 973 |
| clean-z | 685 | 68,104 | 14,379 | 685 |

All panels preserve every measured four-donor feature and peak
array on matched inputs. H1 jobs 25927/25948 preserve the full
308-bag denominator and leave the candidate-empty bag unscored.
Their feature packing used 4.65/4.20 CPU-s and peaked at .67/.63
GB anon. np500 job 25925 used 27.17 CPU-s for packing and 1.61 GB
peak anon. Clean-z job 25939 bound 685 exact acquisition lists
to the deeper signed ledger, with 682 full R25 rosters. It used
11.34 CPU-s and 1.22 GB peak anon. Job 25945 packed the seven
clean-z views in 17.40 CPU-s with .73 GB anon. No tail slot has
an exact-key authorization bit.
[Offline prefix and coverage receipt](../../data/tmp/iso_rag_20261125/wide-donors/eval-prefix-check.json)

The frozen overlay searches once and applies separate per-scan
and per-query cuts at 25 and 64. The existing audited entropy
search source keeps its release hash. Opt in using
`kaggle/build_assets.py --isoformer-donor-width 25` with a
checkpoint enabling `library_donor_readout` and an archive that
reads signed wide bundles. Fit, held, W1, H1, np500 and clean-z
stagers accept `--donor-width 16` through 25. They bind donor
geometry into the input receipt and retain four peak slots.
The packer uses guarded Flash-Entropy retrieval to select the
tail and records measured cosine and modified-cosine scalars
in the existing donor feature layout.

CPU job 25935 passed all 173 integration tests after joining
main’s tensor mask and preserving the frozen entropy hash.
CPU job 25947 passed 48 reader and serving tests after
restricting exact encoding and pooling to the aligned prefix.
The tested producer/reader is ready for a paired training arm.
The fit, held and W1 width changes have fixture coverage. To isolate width in a
trained comparison, screen the same prospective pool for both
arms and identify pure analogs by actual donor metric keys
across all retained slots. An unauthorized exact-identity slot
can still share a key and have strong structural similarity.
