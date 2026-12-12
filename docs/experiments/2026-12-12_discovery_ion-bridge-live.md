---
date: 2026-12-12
line: discovery
arm: ion-bridge-live
status: completed
result: "38732 exposed 845 physical bridge projection. 31,702/34,615 supported slots, 594,756 events, 540,023 theoretical cuts. 2,001 one-sided residual clips vs none on TRAIN."
topics: inverse, architecture, speed
code: scripts/discovery/ion_bridge_live.py
---

## 2026-12-12 · Historical measurement transport

Records find rel-live and ion-bridge found [38571](2026-12-12_discovery_rel-live.md) (.165455 joint vs .182112 Structure on exposed 845), [38575](2026-12-12_discovery_rel-sites-wide.md) (4,739/34,387 unique historical drawings exceed 48 atoms), and [38696](2026-12-12_discovery_ion-bridge.md) (117.9M physical events on 8.85M TRAIN FIT slots). Project precisely the same physical edge support onto the 34,615 signed historical slots in rel_live_inputs.selected order. Preserve literal generated products via the immutable drawn overlay. Freeze and verify before grading. No answers or scores enter the matcher.

Predict >90% supported historical positions, 11–20 bridges per distinct historical drawing, 12–36 hits per slot. Check every graph against the signed 48-slot projection and use the same u-side bitset and two oriented root sites including on contractions. CPU only, 4 CPUs 5 GiB 92s. Predict .009 CPU-h, 2.7 GiB RSS and 1.2 GiB anonymous vs .45 GiB imports plus the source axes, one keyed prefix lookup (~10 CPU-s cold, extrapolated from 38647), and 34,615×~16 events. Verification and fixtures separately 2 CPUs 4 GiB 51s each, .003 CPU-h, 1.15 GiB RSS vs .4 GiB imports plus one pass over ~40MB and source checks. No GPU.

### 2026-12-12 · 38732 release

[Signed historical projection](../../data/tmp/discovery_ion_bridge_live_20261212/projection/receipt.json) e940f880891f5cb86653005c31c3ff97725dfa3dc328450617ea67afb2b75409. All 34,387 physical drawings (33,957 shared plus 430 immutable overlay) reproduced their signed site bytes, including the 4,739 contracted. Every drawing had a keyed cached K1 record. No disconnected drawings. 540,023 bridges (15.70 per drawing, maximum 95, maximum atom index count 99). 594,756 events (17.18 per slot, maximum 176), 31,702/34,615 slots supported. 456,623 nonzero H transfers, 60,489 declared carrier events after avoiding duplicates.

2,001 one-sided residuals reached the ±.32767 Da limit. The chosen ions pass either measured m/z or measured loss while the other witness has a large discrepancy. No rails in 38696/38698. Historical menus admit differing parent compositions, unlike the same-composition train projection. A high rail alone cannot recover the size of disagreement. The retained formula and raw ion tuple permit recalculation. This coverage does not evaluate ranking or labels. [API](../../scripts/discovery/ion_bridge_live.py) uses the exact historical selected order and drawing-local sid. The slot-independent table from unique_sites includes row zero padding. No promotion authorization.

Build 8.97 CPU-s and 3.39 GiB RSS, .98 GiB anonymous scope sample. 38737 independently verified the release, 3.27 CPU-s, .97 GiB RSS, .46 GiB anonymous. 38748 passed both grouping and order fixtures, .46 GiB anonymous.
