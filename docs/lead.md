# Lead working notes

Current state of the lead role. The lead re-reads this after any context loss and keeps it current; the live log is
`data/tmp/aligned_20261116/agents/lead/NOTES.md`. The design and milestones are in [one.md](one.md).
Snapshot of the previous lead's notes: [history/lead-2026-11-12.md](history/lead-2026-11-12.md).

The trunk is `main`, checked out at the repo root. Agent branches merge into it; `kinetics-readahead` was the
trunk until 2026-11-20 and is kept only until every agent has moved over.

## Restart 2026-11-20 (lead session 0849a5f4)

Most agents stopped (usage limits, a reboot). The user asked for new agents with fresh context and novel
perspectives, without losing promising planned or in-progress work. The binding bottlenecks are novel, elegant,
optimal solutions and the time to iterate and test them.

Frame: H1 (CASMI 2022, 154 present targets) gives .370 against .811 internal for the same .510 pipeline, and the
gap is already in W1 stage 1 (.368 vs .733); c2 adds about nothing there. Present-truth ranking that transfers
to new labs and compounds is the main lever, and internal eval cannot be trusted to measure it. Shared facts and
rules for every new agent: [briefs/2026-11-20/common.md](briefs/2026-11-20/common.md).

| Agent | Session | Provider/account | Brief | Worktree |
|---|---|---|---|---|
| bench: transfer-faithful dev panel and fast loop | agent f3b62d1e | codex 09f8da2b | [bench](briefs/2026-11-20/bench.md) | .worktrees/bench |
| judge: same-formula ranker that transfers | agent 971d844a | claude opus, plan1 | [judge](briefs/2026-11-20/judge.md) | .worktrees/judge |
| ideation: first-principles designs | agent 11263690 | claude fable, 787a3e59 | [ideation](briefs/2026-11-20/ideation.md) | root (read-only) |
| tta: test-time adaptation of c2 | 4a9df60e (agent eca59a16) | codex 09f8da2b | data/tmp/lead_briefs_20261120/tta.md | .worktrees/tta |

Open lines from before the restart are listed in [briefs/2026-11-20/open-lines.md](briefs/2026-11-20/open-lines.md).

## Lead process rules
- The lead never pushes from the root checkout; it commits there only, and lead2 (merge operator) runs the suite and pushes main.

## User directives (binding)
- 2026-11-20: the lead owns the project and every decision, including Kaggle; the user is an advisor.
- 2026-11-20: beware many locally decent components that are far from optimal as a whole. AlphaFold 3 (architecture as prior, combined end-to-end training, objectives and gradient paths chosen with care) is the model of how to do it.
- 2026-11-20: be careful with Fable usage. For ideation prefer Astra, Gemini Neon (`agy`) and Opus agents.
- Goal: build something great with the potential for 100%, unbiased by what exists; judge parts by structural ceiling.
- One model, smart architecture: one trunk with forward, prior and writer readouts; proceed fully and ambitiously.
- The novel writer (truths in no database) is the most important part to get optimal. Do not conflate training data
  with the objective. Retrieval and editing are learned instruments, not hardcoded biases either way.
- No hard cost thresholds: highly optimised, no wasted GPU time (AGENTS.md compute section).
- Cautious with compute; smart fast solutions over search and scale; don't cover weak ideas with compute; GPU jobs
  within ~15 min slices; TensorBoard is the progress view.
- Don't sit idle; parallel agents; commit and push OK; no self-attribution. Submissions only on a significant expected
  gain.
- Write decisions down so work does not regress to small changes in the local basin (this file, one.md).

## Agents (lead session a82831c6, in-process)
- graph-writer: `src/casmi/one` (trunk, diffusion, graphs); milestone B (w0). Closed 2026-11-21: its branches
  (one, pair-fuse, make-fast-opt, make-fast-w, decide, make-fast) are archived to `refs/archive/<branch>`; gen ports
  what it needs from `refs/archive/one` (the joint-feasible sampler and scorer, S1's training make-fast).
- forward-one: F on T(G) (branch `forward`); milestones A, A2 (f0 chain, then f1 pooling, E0 vs writer c).
- novel-trunk: series-held-out hold-out v3 (`data/aligned/holdouts/novel_z.parquet`, sha256 0dd228c5...) and the
  SMILES-writer baseline (21316-21326).
- make-fast: casmi.one end to end to near the analytic minimum (packed varlen, optimiser fixed cost, compile, loader).
  Closed with graph-writer (above).
- one-eval: decision rule, catalogue pi head and harness on branch `decide` (done to milestone; waits on checkpoints).
  Closed with graph-writer: `refs/archive/decide`.

## Kaggle
| ref | what | public |
|---|---|---|
| 56972319 | W1 (v10), the served baseline | .484 |
| 58221689 | 11-11, no description | .432 |
| 58262076 | P-A: W1 rank 1 only | .417 |
| 58262078 | P-B: W1 ranks 26-50 | .012 |
| 58492694 | W1 shortlist reordered with writer c2, weight 2 (kernel casmi-w1-writer v1); offline np +.064, e180 +.023 over W1, so LB/offline transfer ~.22 | .498 |
| 58526901 | tail probe: W1 top-formula ranks 26-500 by c2, excl. its 25 | .018 (pred ~.010, line .03) |
| 58583159 | W1 + c2 weight 2 + c2 writer inserts (bias -.5), kernel v4; pred +.017 [+.003,+.05] over 58492694 | .510 |

## Next (2026-11-19)
Hidden-like proxy is enveda-np-examples (np-ex); test.parquet is an e180 placeholder. Loss budget (basin DESIGN.md):
never listed .32, ranks 26-500 .07, in the top 25 but not first .12, formula .01.
1. 21412 done: not the lib row (lib 0 .351, mean row .363, served .348; c2 .669). Because the failure is flat
   across chemistry, basin checked the inputs: they are identical. Swap read 21462 (same np-ex molecules on
   gnps/riken/pluskal spectra: F .34/.32/.45 vs .35 own) says chemistry, not acquisition. F stays e180-side; c2 is
   the hidden ranker; 21297 cancelled. The hidden acquisition stays unknown (test.parquet is the e180 placeholder).
2. Line 2, the never-listed term: verifier-guided editing KILLED by 21421 (F RR .379 < .5). Open: constraint-guided
   completion (per-token read: .58 of -log q sits in the 3 worst tokens). A′ (synthesised-spectra series
   coverage) KILLED: reach@25 .122 vs .111, with no gradient in neighbour proximity.
3. Line 1, ranking on W1's pools: W1 + c2 (+ F) cross-fit np +.069 to +.082, but ~.22 transfer to the LB. Submit
   only an arm that is >= +.05 offline over the weight-2 file.
4. w0 graph writer: reach screen NO-GO (0/65; 19% valid). Pending a likelihood read with the labelling
   correction log(prod_e n_e!/|Aut|) (anchor: median -26.9 vs A -20.9) and a joint-feasible decoder (21467-21470):
   sound model (sampler defect) vs close w0 as a writer.
5. make-fast: precompile done; shape_padding off; autotuned NorMuon default (21408 passed). Next: fused pair
   kernel (pair stream is ~half of Block kernel time, in Triton passes over fp32 z).

Outside rethink 2026-11-19 (Astra 6.2, Gemini neon; `data/tmp/aligned_20261116/agents/rethink/SYNTHESIS.md`).
Both challenge "never listed = no database": ~.12 may be DB-present but cut (low-popularity NPs, the 300-500 cut,
normalisation, in-source adducts). Tests: A, a membership audit (basin); B, prior-floored writer decoding, truth side
on CPU (basin); C, a one-cut piece-assembly ceiling oracle (agent assembly; funding line >= .03 gross MRR). Gemini's
any-order inpainting model is deferred until A-C report.

Toy-model strategy 2026-11-19 (user directive; [toys.md](toys.md)): small, fully trained models that test one mechanism
to a domain's observability ceiling, then widen. T-A observability map, T-B flavonoid discrimination, T-C synthetic
world, T-D class-grammar writer, T-X Astra's own toys; a red team checks the strategy. Results go to ABLATIONS `toy-*`.

Direction 2026-11-20 (user): go hard on de novo (C3); C2 very ambitiously. Agents: c2-rank (listwise C2 ranker,
to be served), lit-denovo and lit-spec (recent literature; critique of our forward/inverse/writer choices).
The toys so far (docs/toys.md, with Astra's corrections): today's writing mechanisms achieve <= .03 each, which is not
a limit; the full-window ceiling and the C2 headroom are unmeasured (the .61-.79 cap and the .30 budget are withdrawn);
the prior's value depends on candidate source; T-B's frozen outer test (folds 1-4, 1,247 views): the fragment-explanation scorer gets RR .405,
beating F (.337) but below c2 on the same clean queries (np-ex .455 vs .644, n=25, missing-score tie fixed), so it is a feature, not the
spectrum reader. The membership trap is withdrawn: fitted and unseen truths sit at the same rival percentile;
real same-formula natural products crowd novel truths (plausibility, not memorisation).

Machine 2026-11-19: NVIDIA userspace 620.70 vs loaded module 615.71 breaks NVML until a reboot. Workaround:
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False`.

Rethink 2026-11-20 (user). Post-hoc channels on W1's top two (the reference veto, isotope carbon counts, intensity
allocation, arbitration) are local-minimum probes, not solutions. Their nulls point at the frame. The lesson is
broader than those runs: do not run a channel whose null analysis already predicts. Near-isomer top-two pairs
explain the same fragment formulas, so any function of that set is near-invariant between them. Those tests stopped.
Two independent rethinks are running, kept apart so neither anchors the other: Astra (c8af77e8) and the agent
`rethink` (data/tmp/rethink_20261120/DESIGN.md). The lead's own read is written in advance in
agents/lead/RETHINK.md. Synthesis follows once both are in.

Iteration speed 2026-11-20 (user). Ambitious ideas must be fast to iterate. A plan costed in GPU-hours, such as the
about 1 GPU-h verifier fine-tune, gets make-fast work before it runs. Profile the real path, write the analytic
minimum, and restructure: cached frozen latents with heads trained on top, one spectrum encode per list, one
structure encode per distinct structure, and experiments in minutes. Unfreeze or fine-tune only after a head shows
signal. Applies to the c2-rank verifier, Astra's f0 read and editor falsifier, and every new training plan.

No timelines 2026-11-20 (user, AGENTS.md). De novo re-checked. The rethink's "about .01" is a rate for today's
mechanisms (one writer at reach 124/688, NP .036 F-ordered). It is not a ceiling and not grounds to deprioritise.
Hidden weight in edit-reachable (.13-.21) and novel (.09-.17) truths is as large as the near-isomer ranking term.
Decision: de novo generation runs at full ambition alongside the shared verifier, not only as its consumer.
- Astra's editor falsifier;
- the FRIGID/MIST audit as the published-baseline reach read on our panel;
- T-C / writer-on-world.
Rank by expected final-score gain, the deciding read and compute cost.

Rethink T1 2026-11-20 (ABLATIONS `rethink-frame`). On held-out measured same-formula pairs, existing readers already
assign spectra to structures as well as a cross-library lookup does: writer .93 pub, .95 np; lookup .85/.86. They are
weak only at Tanimoto >= .7: writer .77 [.61,.93] on 15 formulas, where even the lookup gets .64. Library membership
alone gets .64-.69. So the C2 loss on W1's lists is structure offsets plus near-isomer reading against generated
rivals, not general spectrum reading. Serving score is uncentred: log q(G|S) - log p_train(G) + log pi(G). The
column term is an auxiliary head that must lift the >= .7 band on unseen generated rivals. Next reads: c2-rank's
head read stratified by Tanimoto band, and Astra's repair menu recall by band. Submission 58583159 = .510 is the
incumbent.

Insert placement 2026-11-20 (Astra, challenge_f0_placement). No submission. Frozen f0 + .1q placement of the writer's
emitted structures loses to .510's issued lists. Over all 2,750 queries it is -.085 [-.097,-.072]. The judge proxy
is -.156: .012 gross gain against .168 credit displaced from truths already listed. Every source loses (NP -.137, pub
-.110, e180 -.033). A source/formula-held-out admission calibration still loses .050. The current verifier ranks
generated structures above correct catalogue truths. That fixes the verifier's job: separate truths from generated
near rivals, the c2-rank head read's primary cell.
