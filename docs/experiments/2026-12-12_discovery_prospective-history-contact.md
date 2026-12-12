---
date: 2026-12-12
line: discovery
arm: prospective-history-contact
status: completed
result: "3/845 exposed identities touched FIT directly (2 skeletons, 1 processed recording), 431/845 via broad components, 414 clear. Descriptive only."
topics: eval-protocol, shortcut-leakage, instrument-shift
code: scripts/discovery/prospective_history_contact.py
scratch: data/tmp/discovery_prospective_history_contact_20261212/
---

## 2026-12-12 · FIT contact on historical acquisitions

The public calibration atlas needs a post-grade conditioning flag for previous FIT exposure. Records search for FIT history family, 845 and Morgan recovered [direct library contacts](2026-12-11_v33_reference-ceiling.md), [historical exposure](2026-12-11_discovery_historical-exposure.md) to legacy models and [the attributed historical inverse](2026-12-12_discovery_challenge-live.md). None establishes the actual contact of all 845 identities with the current 70,902 FIT molecules. The historical labels are already exposed. Do not inspect any sealed roster, associated private projection or model outputs.

Use the signed historic 845 in their observed order and [verified FIT-only](2026-12-11_discovery_refit-model-catalogue.md) projection, 424,020 scans. Direct public chemistry contacts are any shared metric or raw annotation after alias closure against the entire open library, nonempty stereo-free scaffold, heavy-atom skeleton or Morgan-2 Tanimoto ≥.65. Report exact mirrors and processed copies separately using [the 38702 rule](2026-12-12_discovery_prospective-raw.md) on every exposed raw scan against FIT. For a broad family flag, include every intervening public draw across the 274,194 corpus owners, all additional historical drawings, precomputed corpus recording edges, aliases, heavy skeletons, scaffolds and Morgan links, before testing for contact against FIT. Propagate direct recording overlap through these components as well. No approved input to the predictor or new cohort. Formula novelty belongs to a separate post-grade read. Predict <5 exact identity overlaps, >30% broad contacts and ≥5 historical timsTOF groups with a broad contact. These diagnostics cannot establish promotion.

2 CPUs 6 GiB 110s. Minimum ~45 CPU-s for exact banded disjoint closure on 274k owners per 38617, plus block projections and authenticated checks ~4 CPU-s. Forecast 52–75 CPU-s (.0209 CPU-h), 1.4 GiB anonymous, 4.7 GiB mapped. Reuse cached public skeleton, scaffold, alias and recording edges. Dynamic profile of 1/32 interleaved fingerprint bands and first contact block, retained in full pass. Tests 2 CPUs 3 GiB 25s, .002 CPU-h/.6 GiB vs imports .3 CPU-s/.15 GiB. Zero GPU.

## 2026-12-12 · Exposure read

39336 and 39357 passed the initial 2 and all 3 fixtures. 39337 reported 58.10 process CPU-s, .884 GiB sampled anonymous, 3.88 GiB peak RSS. Of 10,888,239 recording comparisons, one historical query had a processed link, no direct mirrors. Two others had a matching heavy skeleton with no raw/metric alias, nonempty scaffold or Morgan ≥.65 on any historical query. Historical direct contacts and broad-family contacts answer different questions. The latter permit any public intermediate drawing. 431/845 reach FIT by these paths, including 255/496 timsTOF-only, 118/185 heavy (>550) and 10/27 both. 414/845 clear this screen. No claim that all 431 were learned or that the 414 are independent of other pipelines.

Use `scripts.discovery.prospective_history_masks.masks(ids, PIN)` only after grading, with the matching 845 IDs. Receipt c8272e2dfda54f517812a6ebf40fa70dcc5ebac9fa366b4406d5ef5bad361968 in the cited directory (85,414 bytes including directory entries).
