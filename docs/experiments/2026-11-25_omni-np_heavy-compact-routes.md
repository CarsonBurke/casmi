---
date: 2026-11-25
line: omni-np
arm: heavy-compact-routes
status: completed
result: Packed 83 restored H1/NP500 fallback drawings with exact per-path formula round trips; maximum 3,686/6,458 paths under 8,192. No trained rank result.
topics: omni, architecture, forward-model, np-chemistry, spectrum-density, eval-protocol, speed
---

## 2026-11-25 · Packed heavy fragment formulas under the native tape budget

The [complete geometry audit](2026-11-25_omni-np_heavy-complete-three-cut.md) found +.00973 tight retained TIC on 47 adverse H1 pairs and +.00485 on 91 adverse NP500. Exact three cuts can yield up to 37,420 paths. Among the 83 eligible status-1 drawings, every missing formula fits when it adds one route to the original two-cut tape. The registered CE-FiLM comparison remains separate and can reuse its original signed plans.

**Prediction before the packed overlay.** Preserve all shipped zero-, one- and two-cut paths and their atom, bond and formula identities. Add one exact connected three-cut route for every new formula group. Prefer routes with more non-ring single-bond heteroatom boundaries, breaking ties by the deterministic original cut order. This route policy has no source spectra, truth labels, candidate counts outside a drawing or held readout inputs. Three-cut routes aliasing an already-supported formula do not occupy new slots. Explicitly refuse a drawing when its entire restored formula support cannot fit the declared tape. Unlike the incumbent geometry, a successful compact record has complete zero- through three-cut formula support. Its paths are a compressed witness set.

Repack the 29 H1 and 54 NP500 cap-affected audited rows into small, isolated overlay shards using the normal packed store writer. Read each back through the normal PackedStore interface and check exact formula mapping of every native and restored path. Save source row and content identities plus a hashed packed-row projection. Expect 83 successful round trips and no scope-wide cap increase. No fit, learning input, full-panel score or production change uses the pilot. The confirmed geometry can then be used to version a training and evaluation pack with matching exclusions. Extra unmatched formula mass must remain in the kinetic normalizer and bright absence support.

**Compute.** The targeted fixtures exercise exact new formula grouping, preservation of old route identity and failure on too-small budget. Forecast 5–25 CPU-s (floor 4), .55–.9 GiB anon (floor .5), two slots, 2.0 GiB cap, zero device and 95s. The packed pilot enumerates each of the 83 rows once using the known geometry and the already bound physical graph cache. A complete read of the larger signed geometry audit took 6.15 CPU-s and .99 GiB inner peak. Forecast 8–28 CPU-s (floor 3), .65–1.3 GiB anon (floor .55), 2.0 GiB cap, two slots, zero device and 100s. Keep old stores untouched and publish only complete new shards.

CPU `26473` passed six fixtures in 7 wall-s at .62 GiB anon. The in-budget fixture preserves all original atom masks, formulas and cut witnesses while the undersized budget rejects. Run the complete 83-row packed overlay with the registered declarations.


CPU `26474` completed in 6 wall-s at .61 GiB anon. All 29 H1 and 54 NP500 records reopened through the normal packed reader with exact formulas at every fragment position. The maximum path counts match the analytic bounds, 3,686 H1 and 6,458 NP500. The pilot is 3.2 MiB H1 and 7.2 MiB NP500. Baseline stores and the pending CE-FiLM experiment remain bound to their original layouts. A learned comparison needs a separate sealed fit pack and its corresponding recounted score packs.

[Packed overlay manifest](../../data/tmp/omni_engine_a_20261125/heavy-compact-routes/manifest.json)
