---
date: 2026-11-26
line: path-ion-v2
arm: gap-diagnosis
status: completed
result: H1 heavy .0264 persists on the exact truth formula, with 28/40 reachable truths beyond rank 25; clean W1 equal occupancy is .5476 PathIon vs .6984 Fwd-v2.
topics: forward-model, eval-protocol, architecture
code: scripts/path_ion_v2/diagnose.py
scratch: data/tmp/path_ion_v2_20261126
---

## 2026-11-26 · Signed v1 rank-gap decomposition

Replay the same K128 predictions on H1 heavy, with all
nominees and with the exact measured formula isolated.
Keep the full query denominator and count reached truths
separately. Compute clean W1 native and corrected wins
against the exposure-cleared Fwd-v2 endpoints and repeat
on equal occupied-peak support. These frozen-score reads
can locate damage to formula competition, support and the
correction. Capacity and missing features require a matched
train intervention to distinguish them. Predict that
restricting H1 to the truth formula closes less than
half of its v1–v9 gap, and that the W1 correction moves
pair wins by less than .02. No fitted weights or GPU.
One scan of the bound score ledgers and grouped RR, .004
CPU-h forecast, .001 minimum, .9 GiB anonymous peak,
.4 minimum, two slots and a 2 GiB cap. Aim below two
wall minutes.

[V1 guarded report](2026-11-26_path-ion-fit_guarded-slate.md) ·
[Equal support](2026-11-26_frag-physics_equal-support.md)

### 2026-11-26 · Frozen diagnosis

CPU 26902 used .19 CPU-s inside the signed read and
.61 GiB peak anonymous. H1 has 40 reached truths out of
49 heavy bags. Truth-formula restriction leaves v1
corrected MRR at .026404 and LL at .020001. V9 moves
from .146484 to .148054. All 40 reached v1 truths have
a strictly higher same-formula rival, and 28/40 stay
beyond rank 25 under both candidate populations. Only
three reached truths have a strictly higher wrong-formula
rival. The median higher-key count is 55 for v1 corrected
versus 15.5 for v9 among reachable truths on the right
formula. The slate correction improves six full-slate
heavy queries, harms three and leaves 40 with unchanged RR.

W1 correction changes clean pair wins by +.00258
[−.01246, .01707]. On 693 clean equal-occupancy pairs,
v1 LL/corrected are .55772/.54762 versus Fwd-v2 .69841.
This persists after holding occupied peak masks fixed
within Fwd-v2 and Omni. The graph encoder in v1 is a
real 2×64 packed graph transformer with typed shortest
paths and directed cleaved-bond features. The archive
Fwd-v2 uses 6×256 and nonlinear FiLM route emission
of width 128. V1 has 183k parameters, about 36 times
fewer, with its simpler additive width-32 path law.

V1 already supervises 29,063 crossed multiway rank units.
Ordinary slates cluster around width 63, and member
acquisitions have median one scan versus nine for heavy
H1. Only 734 of 120,855 ordinary rank scans in the
v1 optimizer schedule belong to a neutral mass ≥550 Da
and a slate of width ≥60. Only 26 of these are Na/Cl.
The full audit-qualified tape has 1,298 heavy wide-slate
scan draws and 39 among Na/Cl. The signed candidate
roster caps at 64. V1's loss applies donor centring to
the whole slate, leaving the raw deployment blocker
tail indirectly supervised. These data localize the
problem and motivate increasing capacity and hard-tail
dose. The individual effects of capacity, physical
features and training objective need separate controls.

[Signed diagnostic](../../data/tmp/path_ion_v2_20261126/diagnosis.json)
