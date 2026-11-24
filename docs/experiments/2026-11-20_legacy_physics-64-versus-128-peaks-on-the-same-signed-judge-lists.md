---
date: 2026-11-20
line: legacy
arm: physics-64-versus-128-peaks-on-the-same-signed-judge-lists
status: legacy
result: pooled judge, 61 readable controls: cap64 RR@25 .26452 vs cap128 .25898, 128-64 -.00554 [-.01234,+.00026]; 128 peaks do not help
topics: forward-model, neural-ranker
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 20217 at b2b89c7b
---
### Physics · 64 versus 128 peaks on the same signed Judge lists

The corpus bank already packs the strongest 128 raw peaks without a
relative intensity floor, then excludes the precursor band. The paired
cap64 arm masks all but the 64 strongest remaining peaks by stored
fp16 sqrt weight, with m/z order breaking ties. Both use the original
weights and normalization. This tests removing peaks from the stored
basis. The two pooled Judges were refit from identical initialization
on 128 fixed synth2 and 122 measured hard-negative lists, with the same
token bytes, lists, order, and batch plan. Both scored the identical
861 drawings. The cap affected zero synthetic scans, 342/647 measured
fit scans and 164/307 control scans, removing 18,474 and 8,623 measured
peaks respectively.

On 61 readable protected controls, cap64 RR@25 was .26452 and cap128
was .25898. The 128−64 delta was −.00554 (paired 95% bootstrap interval
[−.01234, +.00026], 4/45/12 wins/ties/losses), contrary to the small
positive prediction. Both placed three truths first. All-64 RR was
.25212/.24684. The mean delta was −.00598 on the 49 bags with at least
one bound truth scan affected by the cap and −.00374 on the other 12.
The full input had lower truth-win rates against far c2 writes by
.032 (219 pairs) and far catalogue rivals by .034 (59 pairs). Far
generated rivals tied (30 pairs). For c2 writes at .5–.7 and ≥.7,
the deltas were −.015 (196 pairs) and −.014 (72 pairs). The
c5-written .5–.7 cell favored 128 by .033 (61 pairs). The fixed
controls give no reason to increase the active read for this pooled
Judge. Transfer to full W1 lists or the leaderboard is unmeasured.

Fit and scoring used 34.25 scoped CPU-s (.00951 CPU-h), .733 GiB
scope anon and 1.425 GiB RSS. Cap64 saved 2.31 s of measured fit wall
time and .135 s of control inference wall time versus cap128. The
RR/exposure reads used .038 CPU-s and the origin/Tanimoto read .227
CPU-s. Zero GPU and no fragment re-enumeration.
[Fit receipt](data/tmp/physics_20261119/peak_cap_first/fit_cpu/usage.json) ·
[Paired ranks](data/tmp/physics_20261119/peak_cap_first/control_read/control_rr.json) ·
[Exposure](data/tmp/physics_20261119/peak_cap_first/control_read/exposure.json) ·
[Origin × Tanimoto](data/tmp/physics_20261119/peak_cap_first/bands/origin_bands.tsv).

