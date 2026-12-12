---
date: 2026-12-12
line: discovery
arm: observed-bridge
status: completed
result: "38812/38814. Portable graph-only path matches all 3,354,174 evidence-policy events over two raw panels. One-sided clips on 4,124,760/8,166,360 events across policy unions."
topics: inverse, architecture, speed, kaggle-serving
code: scripts/discovery/observed_bridge*.py
---

## 2026-12-12 · Does the physical matcher survive raw formula search and deployment?

Records searches for observed-issue, raw-panel and bridge found [the raw menu authority](2026-12-12_discovery_observed-issue.md), [38740–43](2026-12-12_discovery_observed-transfer.md) (230,021 historical and 387,110 prospective physical drawings across policies), [38696](2026-12-12_discovery_ion-bridge.md) using same-composition menu assignments, [38732](2026-12-12_discovery_ion-bridge-live.md) on the earlier alternative historical menus and [38756](2026-12-12_discovery_observed-sites.md) on the portable native graph asset. Compute an independent, frozen input for every raw search policy on the 845 historical and 1,438 prospective menu sets. No answers, grade reads, training or test. Preserve policy-specific physical ids, all stored measurement tuples, all theoretical cuts and all induced links. Discussed with the menu, scoring and model owners. Use a single physical projection per distinct sid and match each owner/structure pair once, even across policies. The deployment-only matcher must give byte-identical results in the absence of a training fragment store.

Predict at least 80% active slots matched, all raw sids available and exact event counts, labels and residuals on direct vs cached substrate. A label-free bound only. CPU via cpujob with 4 workers, 6 GiB, 136s per role for source lookup and menu issuance. Predict .016 CPU-h historical and .020 CPU-h prospective, 3.5 GiB RSS and 1.4 GiB anonymous versus .5 GiB imports, authenticated score and native graph blocks, ~10 CPU-s sequential read per 38766, ~10 CPU-s keyed prefix reads per 38686 plus 4–8 CPU-s authenticated source reads per 38740/43. Verify the portable path by exact comparison on all evidence-policy candidates per role. 4 CPUs 5 GiB 81s, .008 CPU-h per role, 2.2 GiB RSS and 1.3 GiB anonymous vs .4 GiB imports and authenticated frames plus source and comparison bytes. Fixtures 2 CPUs 4 GiB 52s, .0025 CPU-h, .9 GiB RSS vs .4 GiB imports and native JIT. No GPU.

### 2026-12-12 · Signed raw projections and cache-independent verification

[38797 exposed history](../../data/tmp/discovery_observed_bridge_20261212/history/receipt.json) b28288f3c639bb09bb8abf96c24b0081eeea0daec1e874acc22253348ae2cd3f, 278,091,587 bytes. 230,021 distinct drawings across 232,255 owner/drawing pairs, 139,410 direct prefix reuses. 3,506,217 theoretical bridges and 3,321,735 assignments across all policies, 1,733,160 one-sided rail values. Of 108,096 active positions, native / evidence / conditional have 98,645 / 94,887 / 91,235 with support. 20.41 CPU-s, 2.85 GiB RSS, 1.02 GiB anonymous.

[38800 prospective](../../data/tmp/discovery_observed_bridge_20261212/prospective/receipt.json) f112fc51dcaf01c992df85c69b1aa3fe23c9ea2754e4fc2a292ac2d8aaa94460, 390,913,778 bytes. 387,110 physical drawings across 390,791 pairs, 198,565 prefix reuses. 4,112,972 theoretical bridges, 4,844,625 events, 2,391,600 one-sided rail values. 164,391 / 156,586 / 145,858 of 180,580 positions supported. 21.75 CPU-s, 3.49 GiB RSS, 1.11 GiB anonymous.

38811 passed all three owner, ordering, empty and adduct fixtures. [Independent replay](../../scripts/discovery/observed_bridge_verify.py) 38812/38814 recovered all 1,678,251/1,889,451 evidence-policy theoretical bridges and 1,342,567/2,011,607 events exactly from the portable package without MolStore. 10.43/12.10 CPU-s, 1.48/1.55 GiB RSS, .82/.85 GiB anonymous. No candidate, measured tuple or unsupported bridge discarded. The residual rails are material. Raw search admits alternative assignments to the neutral parent. Testing them on a fragment with the original carrier alone misstates the complementary mass when the parent carrier changed. [Follow-up](2026-12-12_discovery_bridge-channel.md) tests reassignment with unchanged menus before looking at scores.
