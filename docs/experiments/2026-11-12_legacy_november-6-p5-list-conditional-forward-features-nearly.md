---
date: 2026-11-12
line: legacy
arm: november-6-p5-list-conditional-forward-features-nearly
status: legacy
result: P5 training-free list-conditional forward aggregates add +.0006 [-.0034,+.0045] over P6 base; as swap recover ~90% (.069 of .077) of fwd_* value; no new evidence channel
topics: forward-model, decision-layer-2q
parent: 2026-10-19: D control completed; selected-pair structure specificity
moved_from: ABLATIONS.md line 6885 at b2b89c7b
---
### November 6: P5 list-conditional forward features nearly replace `fwd_*` inside P6 but add nothing to them

Protocol: [redesign log](docs/history/compute-efficient-redesign-2026-11-05.md#2026-11-06--p6-gain-traced-to-route-features-p5-built).
`src/casmi/studies/p5.py` re-aggregates the cached fwd-v2 per-peak densities within each (query, formula)
group, with no training: `p5_resp_u`, `p5_resp_f`, `p5_borda` (one global noise share eps .5, since
the dump has no gate). P6 at smooth 0.03 with `--extra` (mlq 18087, 18088); paired bootstrap on the saved OOF
RR, `poe.readout`.

| arm | headline | paired Δ [90% CI] | cells Δ |
|---|---|---|---|
| `p5_add` (base + P5) vs P6 base | .5953 | +.0006 [−.0034, +.0045] | all within ±.007 |
| `p5_swap` (P5 instead of `fwd_*`) vs `abl_fwd` (no forward) | .5863 | +.069 [+.045, +.094] | pub/C2 +.091, np/C3 +.107, pub/C3 +.051, np/C1 −.006 |
| `p5_swap` vs P6 base | | −.008 | np/C1 −.030, np/C3 −.014, pub/C3 −.010 |

- Three gate-free, training-free aggregates recover about 90 % (.069 of .077) of what `fwd_ll`, `fwd_explained`
  and the learned `fwd_readout` give P6, and pub/C2 fully (.700 vs .702). Standalone they are no better than
  `fwd_ll` (same-formula RR `resp_f` .401 vs .398), so the combiner, not the aggregate, does the work.
- They add nothing next to `fwd_*`. That is expected if both are readings of the same densities. The
  "Same-formula losses" analysis puts the errors in those densities, which no re-aggregation can fix.
- Untested: an exact P5 with fwd-v2's per-candidate gate. The cached dump omits the gate, and a global eps
  tracks `fwd_ll` at only .75 within formula groups. The missing ~10 % may be the gate's.

Reading (revisable): P5 doesn't open a new evidence channel. Within-formula forward discrimination is
limited by the forward model's densities, not by how they are pooled. The compute angle is small: `fwd_readout`
is already a cheap readout model.

