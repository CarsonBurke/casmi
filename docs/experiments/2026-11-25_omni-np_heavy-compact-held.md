---
date: 2026-11-25
line: omni-np
arm: heavy-compact-held
status: completed
result: Sealed H1/NP500 K128 compact pilot overlays reopen in the standard reader; 595 changed edge keys recounted, 2,627,331 reused, identical FP aliases, max window 27/32.
topics: omni, architecture, forward-model, np-chemistry, eval-protocol, speed
---

## 2026-11-25 · Read-ready compact heavy fallback overlays

The [complete geometry audit](2026-11-25_omni-np_heavy-complete-three-cut.md) cleared H1 on 47 adverse same-formula pairs. The [packed pilot](2026-11-25_omni-np_heavy-compact-routes.md) reopened 83 compact routes under the native cap. This build makes the pilot inspectable through the standard H1-K128 and NP500-K128 reader without reconstructing either complete molecule store or changing bag or candidate identities.

**Before building.** Verify the original and replacement graph records against the signed pilot. Reflink the exact baseline molecule-store arrays and append the 29 H1 and 54 NP500 packed variants at new physical rows. Replace all occurrences of the affected drawing rows, including candidates that originally appear as rivals in other bags. Preserve signed query/bag identity, candidate order, rank, eligibility, formula, fixed masses and acquisitions. Stable physical drawing and scan IDs remain the source of truth for audit. Keep the original fingerprint vectors and alias only the packed physical row map. The no-library scorer with its existing FP features can consume the result. The overlay intentionally contains the original diagnostic's fixed audit drawings, so a rank read on this overlay alone would be a pilot comparison, not a complete heavy-policy promotion test. This builder never supplies data to fit.

For every changed physical drawing–scan key, reproduce its baseline edge count through the exact native CPU count, then recount the replacement's complete isotope geometry. Copy every other signed count unchanged. Demand the full read table's key set, complete coverage of the exact signed K128 bags, and the native 32-row hit cap. Predict all 83 replacements append, the baseline depths exactly match, and the replacement grids have more edges while the maximum window stays inside 32. Evaluate fingerprint parity by gathering the old and replacement rows. No new training or GPU scoring is proposed for this build. A matched learned read requires held-safe fit-side restoration on a policy selected independently of these held truth labels.

**Compute.** The focused remap fixture verifies dtype/order and that repeated bags share physical-edge keys. The seven-test suite is forecast at 5–22 CPU-s (floor 4), .55–.85 GiB anon (floor .5), two slots, 2.0 GiB host, no GPU and 95s. The real builder touches the original packed headers, the 83 exact variants, a fixed width of 16 scan instances at a time, and the signed ledger once per panel. Expect order 1–4k changed draw–scan keys, 12–75 CPU-s (floor 8), 1.2–2.6 GiB anon (floor .9), and no byte-for-byte molecule-store copy. Declare 3.5 GiB host, two slots and 180s with no GPU.

CPU `26479` passed seven tests in 7 wall-s at .62 GiB. The signed K128 membership review found 138 H1 and 385 NP500 changed physical keys inside the actual bag slates; the underlying full source tables cover additional instances of the affected drawings. Run the registered full overlay builder at the original caps.

CPU `26480` completed at .96 GiB anon in 16 wall-s. Exactly 210 H1 and 385 NP500 physical pairs were recounted in the full ledgers, with maximum windows 18 and 27. The H1 and NP500 K128 projections changed 44 and 76 candidate occurrences. All indexed FP vectors are identical.

**Before the final seal check.** The first output inherited the baseline build's `iso_rag_native_binding`, whose protected store points to the old row IDs. Drop that field from the overlay, set its packed rows identity to the exact remap hash and check cloned destination columns have unique inodes before append. Rebuild the isolated output with unchanged inputs and counts, then reopen it through the standard read loader inside the builder. Expect exactly the same 210/385 changed pairs and max widths 18/27. Allow 14–50 CPU-s (floor 10) and .9–2.3 GiB anon (floor .8), two slots, 3.5 GiB host, zero GPU and 150s.


### 2026-11-25 · Counted read overlays sealed

CPU `26484` reopened both final read tables in the stock loader in a 12 wall-s lease with .87 GiB anon. The primary evidence denominators and exact raw acquisitions remain unchanged.

| Read | Packed variants | Remapped K128 candidate occurrences | Full-ledger keys recounted / copied | K128 physical keys covered | Widest window |
| --- | ---: | ---: | ---: | ---: | ---: |
| H1 | 29 | 44 | 210 / 995,689 | 255,562 | 18 |
| NP500 | 54 | 76 | 385 / 1,631,642 | 290,634 | 27 |

The isolated arrays share extents with baseline data and retain their own destination inodes. Their exclusive disk use was 20.75 MiB H1 and 14.34 MiB NP500 with both variants present. Baseline FP vectors are shared byte for byte. The final manifest binds the patched table, packed-row identity, copied and recounted edges, and FP row aliases. Rank reports must continue to use the upstream truth and variant metadata. These outputs cover the geometry pilot only and provide no MRR estimate.

[Sealed overlay manifest](../../data/tmp/omni_engine_a_20261125/heavy-compact-held-sealed/manifest.json)
