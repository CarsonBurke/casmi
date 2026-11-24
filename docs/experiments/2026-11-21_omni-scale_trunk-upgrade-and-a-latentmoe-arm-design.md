---
date: 2026-11-21
line: omni-scale
arm: trunk-upgrade-and-a-latentmoe-arm-design
status: legacy
result: pre-registration only: AttnRes trunk arms A/B (exact warm start, predicted S1 sel +.002, W1 top1 +.002) and held LatentMoE arm with leak probe; no run yet
topics: omni, architecture
parent: 2026-11-20: omni-scale, is omni under-trained or under-sized? (agent omni-scale; brief `docs/briefs/2026-11-20/common.md`; code `src/casmi/omni/{train,mine}.py`; runs `runs/omni/ladder/omni-{long,w}`, `runs/e2s/ktrain/kin2-w`; scratch `data/tmp/omniscale_20261120/`)
moved_from: ABLATIONS.md line 23126 at b2b89c7b
---
### 2026-11-21 · omni-scale: trunk upgrade (attention residuals) and a LatentMoE arm · design, registered, priced (no run yet)

The lead asked for these after the user challenged the scout's rejections
(lead-notes-for-successors.md, "Architecture: revisiting").

**Where it goes.** The trunk is S's atom encoder: fwd-v2's `MoleculeEncoder`, six pre-norm
`TransformerBlock`s at d 256 over heavy atoms plus a global token. Q's two-layer trunk is too shallow
to matter. In m1's recipe the trunk is core, so every loss trains it. The chain is fwd-v2 (6,300
steps, about 22 GPU-min from tb) → kin2 (16,400 steps at 31 ms, about 8.5 min) → m1 (2,832 steps
at 84 ms; jobs 22567 and 22608, about 11.5 min with in-run reads).

**Arm choice: Full AttnRes, not hyper-connections.**
- What AttnRes does: each sublayer (12 of them: attention and MLP per block) takes as input a softmax
  mixture, per token, of the embedding and every earlier sublayer's output. The weights come from a
  learned pseudo-query w_l against RMSNorm(v_i). The final LayerNorm reads the same kind of mixture.
- An exact warm start, which neither the scout nor the papers needed:
  - Every reader of the residual stream here is a LayerNorm (ln1, ln2, the final ln).
  - So with w_l = 0 and the mixture scaled by its source count, AttnRes computes the sum residual
    exactly.
  - That lets it load fwd-v2's and kin2's checkpoints with the same function at step 0. The only new
    parameters are 13 zero vectors of size d, and they are the arm's only extra keys.
- Cost: about 13·d multiply-adds per token per sublayer against about 12·d² for the block, so under
  1%. That is matched compute at matched steps.
- Why not mHC: its n-stream width is aimed at the stability and representation collapse of deep
  stacks. This trunk is six layers with healthy gradient norms, so it targets nothing here.
- Claim tested: the trunk's "failures are shortcuts, not depth" is untested. AttnRes tests whether
  content-dependent depth selection buys accuracy at this depth.

**Arms and controls.** All reads are fp16, strict HELD_EXCLUDE, by stratum: np/C2, np/C3, pub/C2,
pub/C3, e180, panels, and NP-database membership. Best-of-spellings is primary, with the one
representative as the bound.

| arm | trains | control | GPU-min (arm + control) |
|---|---|---|---|
| A: m1's recipe + AttnRes, warm from kin2 | m1's 2,832 steps | m1's recipe rerun in the same snapshot | 2 × (11.5 + 8 reads) ≈ 40 |
| B: AttnRes from scratch through the chain | fwd-v2 → kin2 → m1 | the same chain rerun | 2 × (22 + 8.5 + 11.5 + 8) ≈ 100 |

- A uses m1 itself as the control (about 20 GPU-min) only if a CPU check shows the snapshot builds
  m1's plan byte for byte.
- B is where the claim actually lives. In A the blocks were trained without depth selection, so a null
  in A is about fine-tuning, not about the idea.

**Predictions.**
- A, against its control:
  - S1 sel: +.002 [−.006, +.010].
  - W1 top1 all: +.002 [−.008, +.012].
  - np/C3: .00 [−.04, +.04].
  - Spectrum NLL: within ±.01.
  - The learned depth weights move off uniform (entropy below .9 of its maximum) in at least the last
    two blocks.
  - Falsified as a gain if S1 < +.000 and W1 all < +.000.
- B, against its control:
  - fwd-v2's validation NLL: −.010 [−.030, +.005] per spectrum.
  - Downstream S1: +.004 [−.006, +.014].
  - np/C3: +.01 [−.04, +.06].

**LatentMoE arm (C), designed. Recommended held** (lead-notes UPDATE: "MoE is shelved"; common.md 0c420ab,
"a population trade-off is a bug report").
- Design:
  - The MLPs of S's last three blocks become E = 8 experts in a latent of d/2. They are entered by a
    shared down-projection and left by a shared up-projection, top-2.
  - Active FLOPs match the dense MLP.
  - It starts upcycled: experts copy the dense MLP's weights projected into the latent. This is not
    exact, so it trains from kin2's stage.
- Routing: on the token state alone. S sees only the molecular graph, with no spectrum or source input,
  so library identity can enter only through chemistry.
- Leak probe:
  - A logistic probe, from each training molecule's mean routing distribution to its spectra's source
    library, scored as group-cross-fitted AUC.
  - Compared against the same probe on chemistry alone: NP-likeness, formula features, and a 64-d PCA
    of the fingerprint.
  - Leak = AUC excess over chemistry, with a bound of .02 (to be argued, not a gate).
- Price: about 20 GPU-min for the arm. It reuses A's control if trained the same way; otherwise B's
  kin2 stage adds about 8.5 min. The probe is about 2 CPU-min.
- Why hold: m1's split (pub/C2 +.031, np/C3 −.063) is first to be audited as a shortcut (common.md
  0c420ab, steps 1-3). Do that on CPU before adding capacity.

