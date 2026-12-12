---
date: 2026-12-12
line: discovery
arm: observed-ion-tail
status: completed
result: "39254. 96 slots retain 13,448/88,289 historical and 79,212/830,750 prospective reciprocal pairs, 1,252,477/10,196,814 on TRAIN receiver. Both ends missing on 65,989/686,517/8,103,655 pairs."
topics: inverse, architecture, dev-panels
code: scripts/discovery/observed_ion_tail.py, scripts/discovery/observed_ion_tail_issue.py
scratch: data/tmp/discovery_observed_ion_tail_20261212
---

## 2026-12-12 · What evidence is missing after 96 measured ions?

Records searches for opt-ions, writer-input and 39138 located [the physical repeat audit](2026-12-12_discovery_ion-transfer.md), [the Writer V5 audit](2026-12-11_discovery_writer-input.md), [the signed 96 tuples](2026-12-12_discovery_rel-ions.md) and [the raw hazard result](2026-12-12_discovery_observed-event.md). TRAIN receivers retain 1,693,564/17,351,851 peaks and .921 mean scan current, with 177 scans missing entirely. Older V5 repeats used another representation. Preserve every omitted occurrence as an address into its authenticated scan. Recover all original retained addresses by matching the stored tuples and their physical tie rule. Keep exact occurrence duplicates as separate measurements. No grades or answer joins.

On all 18,038 receiver and 845/1,438 raw history/prospective owners, compare within-precursor unique reciprocal non-intact measurements at 5 ppm, with same adduct and ≤10 ppm precursor difference. Use every qualifying scan pair for the audit, the nearest-previous convention to reproduce 38457, and a +11.2334 mDa decoy shift for mass-density context. This is a measure of recurrence, not independent chemical verification. Count lost repeated peaks that still have a retained counterpart, lost peaks whose counterpart is also absent, different-energy response loss, and coverage by a second 96 positions ordered without any labels. Predict >60% repeat occurrences lost on receiver, >35% on each raw panel, >50% of raw true reciprocal pairs disrupted by the width, and >5× the shifted-null count on all panels. Build signed occurrence maps on all three panels without a duplicate raw measurement store. Prioritize physically aligned sparse measurement increments on the raw products menus.

CPU fixtures via cpujob, 1 CPU, 2 GiB, 47 s, .003 CPU-h and .65 GiB RSS vs .001 CPU-h .35 GiB imports and synthetic JIT. Authenticated raw and receiver pass 2 CPUs 5 GiB 103 s incl isolated acquisition and first compile. Forecast .016 CPU-h, 3.2 GiB mapped RSS, 1.3 GiB anonymous vs ~.005 CPU-h 1 GiB mapped .5 GiB anonymous from 38498 physical opening, source block traversal and at least 17.35M occurrence reads. No GPU. Use an analytic overlay cost projection before deriving additional physical events.

### 2026-12-12 · Complete retained and omitted occurrence maps

39246 passed tie multiplicity, empty owner, changed input and reciprocal repeat fixtures (6 s with JIT, .15 GB anonymous). [39254 receipt](../../data/tmp/discovery_observed_ion_tail_20261212/issue/receipt.json) 4c96ccc3, 9.55 CPU-s, 12 s wall, 4.01 GiB peak RSS, .76 GiB anonymous. The nearest-previous TRAIN check recovered exactly the 79,476 scan pairs and 4,490,775 matches in 38457. With every qualifying pair, sustained within 5 ppm on both axes and same adduct within 10 precursor ppm, the 96 slots retain the following. Mean current uses equal weight per scan, unlike the original per-owner mean. The decoy uses +11.2334 mDa on the later acquisition. A recurrent observation may take part in several pair witnesses. No answers or protected inputs were used.

| Panel | Scans | Retained / measured occurrences | Retained scan current | Recurrent occurrences kept / measured | Matched pairs kept / measured | Both missing | Shifted-null pairs |
|---|---:|---:|---:|---:|---:|---:|---:|
| History | 2,053 | 68,673 / 389,815 | .9208 | 24,732 / 144,606 | 13,448 / 88,289 | 65,989 | 10,288 |
| Prospective | 8,369 | 121,718 / 1,454,249 | .8482 | 80,097 / 999,521 | 79,212 / 830,750 | 686,517 | 62,681 |
| TRAIN receiver | 106,004 | 1,693,564 / 17,351,851 | .8930 | 1,348,435 / 11,930,849 | 1,252,477 / 10,196,814 | 8,103,655 | 877,135 |

History/prospective/receiver respectively lose median 78/31/68 measurements per scan. For pairs measured at distinct known collision energies, 11,718/83,276, 62,686/719,782 and 1,101,760/8,722,611 survive. A separate 1,304 prospective acquisitions were excluded upstream of the allowed monomer projection. They do not enter the denominator or the address extension. A further 96 slots prioritizing repeat support lift retained repeat counts to 52,340, 163,311 and 2,838,941, while retaining .9537/.9057/.9356 scan current. Most lost repetitions still require additional capacity.

### 2026-12-12 · Sparse raw products extension protocol

Build one increment per extra 96 observed occurrences, preserving each member's original candidate axis. Never charge an existing measurement twice. Store all measurements, including those with no hypothesis, as addresses in the signed occurrence grid. Preserve each pre-existing parent-channel assignment. History has no completely omitted scan and prospective has 22 on one 118-scan owner. Resolve only these new carrier variables using the identical physical rule, splitting candidate groups when required without moving slots. Contract under CPU via cpujob. Synthetic owner, replay, regrouping and empty cases 2 CPUs, 2 GiB 49s, estimated .003 CPU-h /.8 GiB vs .001 CPU-h /.45 GiB imports and JIT. Representative sample of 192 live virtual pages on each raw role incl densest case, K1 and K2 alignment and aperture, 2 CPUs 4 GiB 68s. Forecast .006 CPU-h, 2.4 GiB mapped and 1.5 GiB anonymous peak vs .003 CPU-h /.9 GiB minimum to open and authenticate both layers. Predict total 100M–400M extra K2 events across raw roles and over half of background occurrences without a K1 explanation on their candidate. Whole-role cost revised after profile. No GPU.

### 2026-12-12 · Sparse increment profile

39299 exposed that the reference `modal.condition` moves active slots to the left after a new profile split, while the incremental reader must keep the original column. Restore the reference span counts before comparison. 39302 passed omitted-scan splitting, reassignment, per-profile K1 and K2 parity, empty extra and retained substitution checks, 4 s and .45 GB anonymous. 39309 on 192 virtual pages per role observed 1,334,483 / 1,513,864 slot-peak opportunities with 109,833 / 78,499 K1 and 1,491,065 / 752,541 K2 events. The complete history/prospective tapes contain 5,963/21,347 virtual pages (3,658/14,464 acquisition pages), exactly 41,075,526/170,023,168 added opportunities. 11.28 CPU-s and 1.91 GiB mapped RSS, 1.39 GiB anonymous. Added events project to ~130M K2, ~12M K1. Each profile of 64 takes .11–.32 CPU-s warm.

Publish signed products append only via cpujob 4 workers 5 GiB 116 s, bounded two blocks per worker. Expect .024 CPU-h, 2.8 GiB RSS and 1.9 GiB anonymous vs minimum .014 CPU-h for authenticated input reads + measured warm physical matching and 1.25 GiB resident inputs/compiled runtime. Include cross-page reciprocal witness orientation, candidate-level exposures and new unique support. Keep the existing K1 and K2 releases unchanged. Verify the sparse reader on a signed first additional page and scattered row set with CPU-only 2 workers, 4 GiB, 58 s, estimated .006 CPU-h, 2.6 GiB RSS, 1.65 GiB anonymous vs .003 CPU-h 1.2 GiB minimum for opening and hashing the inputs.

### 2026-12-12 · All raw products increments

[39332 products append](../../data/tmp/discovery_observed_ion_tail_20261212/increment/receipt.json), 74252a21, verified by 39355. Original owner and slot columns remained stable for every additional ion, including the 22 new scans. No actual carrier split was needed. Stored 443,623,195 and 1,066,432,555 bytes. 69.07 CPU-s, 27s wall, 2.22 GiB mapped RSS and 1.62 GiB anonymous. [39355 verified index and compacted support](../../scripts/discovery/observed_ion_pages_verify.py), direct reprojection of sparse noncontiguous high-confidence pages reproduced exact paired observations. 8.73 CPU-s, 2.70 GiB mapped and 1.54 GiB anonymous.

| Role | Extra pages | K1 events | K2 events | Extra recurrent K1 only | Extra recurrent K2 only | Recurrent both |
|---|---:|---:|---:|---:|---:|---:|
| History | 5,963 | 3,127,951 | 39,865,428 | 476,567 | 5,038,768 | 537,114 |
| Prospective | 21,347 | 8,593,149 | 87,830,902 | 2,860,916 | 29,521,117 | 2,624,169 |

`observed_ion_pages.load(role,v,two)` uses the resolved products virtual table and matching K2 inventory. `.bridge` and `.two` expose the original graph coordinates plus additional evidence. `.origin` points to the original virtual owner while the original candidate column remains fixed. `.links()` resolves the strongest recurring counterpart from the retained and appended rows, returning a flat directed mark index or −1. `.select(max_pages=1,require_flags=REPEAT)` yields 590/1,515 additional rows and 4,197,607/8,439,703 K2 events. Explicit row and peak masks are supported. For exact extension the nonlinear K1 message needs one shared pool over the same original directed bond across all pages. Each emitted observation is charged once under its actual profile, including background support. The measured row count is unchanged. The occurrence maps contain no hypothetical peaks outside the eligible monomer acquisition projection.
