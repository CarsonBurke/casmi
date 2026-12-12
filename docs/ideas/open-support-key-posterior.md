---
idea: open-support-key-posterior
title: Infer one posterior over reachable and unreached metric keys
status: open
since: 2026-11-28
pitch: Use the same spectrum-conditioned distribution to judge and discover metric keys, and spend search on the actions with the largest expected reciprocal-rank gain.
topics: architecture, decision-layer-2q, generation, retrieval-recall
---

# Infer one posterior over reachable and unreached metric keys

## Claim

A joint spectrum-conditioned distribution over metric keys can rank known answers, generate unknown structures and decide where to search next. Reference matches, catalogue retrieval and graph generation reveal subsets of the same distribution. Keep probability mass for keys still unobserved and integrate over formula, adduct and graph spellings. Allocate search to expected improvement in the issued list. A novel graph and a library match compete on the same exact-key event, and the posterior can use any spectrum or structure evidence that changes that event.

The decision and absence model extends [novelty belief](novelty-belief.md), with the model reading the [database as memory](database-as-memory.md) and treating [formula as uncertain](formula-distribution.md).

## Attempts

### 2026-11-28: Archived support, order and action oracles

W1 class-weighted fixed-key order has +.17709 of headroom and missing keys +.12727. A perfect per-owner decision between the two W1 OOF recipes buys only +.01545 relative to their stronger arm. The release-relative clean K16 append buys +.00198 on masked C3. The system needs independent evidence to change within-slate order and additional support on genuinely absent truths. [Tape experiment](../experiments/2026-11-28_ideate-system_tape-headroom.md) · [Exact-parent append](../experiments/2026-11-28_kaggle_active-v8-v7fix-slotfill-append.md)

Failure locus: comparison

### 2026-11-28: Attack on the comparative evidence and discovery routes

W1 rank 2–5 C1/C2 promotions offer +.05886 of weighted headroom, of which only +.00771 is on owners with any qualified archived replicate comparison to a higher rival. Clean K48 reaches just six unique z_np owners beyond the expanded catalogue and local-edit support. Neither the available repeat evidence nor wider draws from the existing writer suffice for +.02 on the stipulated mixture. [Independent stress tests](../experiments/2026-11-28_ideate-system_ordering-redteam.md)

Failure locus: inputs

### 2026-11-28: Two archived readers nominate a top-five challenger

Agreement among frozen whole-list readers loses .01596 weighted W1 C1/C2 and .03139 H1, while gaining .01000 on NP500 against a weaker M1 parent. Gross W1 rescue .00574 falls below the .01 gate even before damage. [Matched replay](../experiments/2026-11-28_ideate-system_consensus-challenger.md)

Failure locus: inputs

### 2026-11-28: Candidate null confined to top-two reordering

On the fixed NP500 blend, cached background subtraction only for top-two order still loses .0180 MRR. Requiring at least four same-formula controls for both candidates reduces coverage to 49/500 and gives −.0010. Right–wrong fixed-drawing rho stays near .138 with either local variant. [Local correction](../experiments/2026-11-28_ideate-system_local-null-challenge.md)

Failure locus: inputs

### 2026-11-28: Protected slots at the native append boundary

All 20 accepted clean exact truth keys on frozen v7-fix W1 C3 already issue somewhere. Perfect top-one placement buys .01055 at .39 class weight. Moving every one to rank two buys .00528. The +.01 budget leaves almost no margin for false challenges or lower placements. [Exact-parent frontier](../experiments/2026-11-28_ideate-system_protected-issuance-frontier.md)

Failure locus: inputs

### 2026-11-28: Independent references on the incumbent's higher rivals

For W1 C1/C2 top-five losses, one or more higher rival has copy-closed independent reference coverage for .02326 weighted oracle gain. Requiring coverage of every higher rival leaves .01076, and requiring one sole rank-two blocker leaves .00701. Independent presence does not imply query acquisition compatibility. [One-sided bound](../experiments/2026-11-28_ideate-system_one-sided-reference.md)

Failure locus: data

### 2026-11-28: Partial movement past referenced and wrong-formula rivals

Exact rank movement past only the eligible keys gives .01460 weighted W1 C1/C2 headroom, with .00024 from interaction and a broad interval. The oracle assumes all independent references can disprove their rivals. [Partial comparison](../experiments/2026-11-28_ideate-system_partial-veto-composition.md)

Failure locus: inputs

### 2026-11-28: Allocate fixed writer attempts by early distinct valid keys

At equal draw cost, no blind 64-to-512 depth policy beats 12/204 z_np exact truths from uniform 256. Assigning depth with labels gains one, and the apparent early diversity direction reverses across z_np and far W1. [Adaptive depth test](../experiments/2026-11-28_ideate-system_adaptive-prefix-depth.md)

Failure locus: inputs

## Revision 2026-11-28

The joint likelihood can be evaluated as a small exact-key decision before
implementing open support. Freeze the incumbent's physical finalist drawings and
same-formula slots. Combine tempered log evidence from generators and forward
readers, using acquisition counts to distinguish repeated evidence from useful
complementarity. Compare complete and partial source availability and insist on
protection of the incumbent's correct first places.

### 2026-11-28: Joint likelihood on frozen same-formula finalists

The seven-engine K5 chooser finds 115 of 349 W1 incumbent mistakes, or .330 [.273,.389]; .752 of the 153 completely covered cases. Physics-v5/v8 and Forward-v4/CasReadout have error phi .765 and .669. Pure acquisition-count-calibrated PoE loses .05630 W1. Anchoring to incumbent order leaves +.00202 W1, +.00241 H1 and −.00233 on NP500, and count conditioning loses .00086 versus pooled calibration on W1. This closes the static arm pending an independent decision-specific reliability signal. [Tape and fit](../experiments/2026-11-28_ideate-system_joint-likelihood-finalists.md)

Failure locus: objective. The oracle chooses the correct specialist with labels, while the fitted score can only assign average reliability to the available sources. It fails to protect the incumbent on harder observations.

### 2026-11-28: Conditional reliability on the frozen likelihood shortlist

A family-held listwise combiner using reader agreement and contrast concentration gives +.00227 W1, +.00473 H1 and −.00073 NP500. Its W1 delta versus the scalar incumbent-anchored combiner is −.00061 [−.00214,+.00092]. A 2:1 override helps just three W1 first places and harms one. Of 196 uncovered W1 misranks, only 62 are literal scoring misses inside the decided horizon. [Coverage and calibration](../experiments/2026-11-28_ideate-system_joint-likelihood-reliability.md)

Failure locus: inputs. The taped confidence measures do not identify when a changed ranking is more trustworthy than the original.

### 2026-11-28: Nested exact finalist support

The any-reader oracle on 349 exact same-formula W1 misses falls from 115 wins at K5 to 82 at K10 and 44 at K25. The any-width chooser reaches 120/349 [.286,.398], adding just +.00385 weighted RR. [Width replay](../experiments/2026-11-28_ideate-system_joint-likelihood-width.md)

Failure locus: inputs. Wider lists introduce unscored rivals and scored alternatives that overturn the oracle's previous preference.

### 2026-11-28: Exact expected reciprocal rank on five finalist keys

With the same existing signals, class-weighted Plackett–Luce training improves its own W1 held expectation from .84509 to .86886, yet loses .00157 [−.00346,+.00025] deterministic weighted MRR relative to class-weighted categorical fitting. Final paired effects over the incumbent are +.00083 W1, +.00565 H1 and −.00067 NP500. A coherent exact-key posterior still determines the expected-MRR-optimal issued order under a fixed shelf. This empirical objective changes score sharpness without identifying the missing likelihood. [Direct ranking record](../experiments/2026-11-28_ideate-system_direct-finalist-mrr.md)

Failure locus: objective. The chosen score-noise distribution rewards removal of stochastic uncertainty that the deterministic serving order never had.

### 2026-11-28: Coverage transport for the existing composition refit

The three new proposed composition channels take 85/153 old covered K5 cases to first. Only 13 of 196 uncovered native misses have a usable exact observed comparison at their required horizon, with three winners. Scenarios with nonincreasing borrowed depth rates give 23–57 additional firsts and +.010–.025 gross W1-weighted RR after absent-C3 stress, before realized conversion or displacement. The existing full-shelf held refit can adjudicate that interval. [Coverage transport](../experiments/2026-11-28_ideate-system_composition-coverage-headroom.md)

Failure locus: comparison. A seven-source complete-case rescue rate does not identify performance where the three-source intervention adds coverage.

### 2026-11-29: Train the top-formula hypothesis order on incumbent hard rivals

A pinned literal issuer oracle measures +.04756 issued W1 MRR over all
2,736 archived owners and +.16998 on the 23 genuinely PubChem-absent C3
owners. This comparison grants knowledge of the truth among the existing
hypothesis slots. The experiment trains a Forward-pathway residual for
those choices with actual rival margins and native reciprocal or matched
foreign observations. The fit and independent issued gain remain pending.
[Record](../experiments/2026-11-29_c2-next_final-order.md)

Failure locus: pending. The oracle measures room within the fixed support.

### 2026-11-29: Measured frozen-issuer decision

The Forward-pathway residual selected at the end of the approved tranche
adds +.00709 issued W1 MRR [+.00331,+.01087] across seven lanes. It adds
+.03507 on difficult issued catalogue-present owners and +.06658 on 23
genuinely PubChem-absent C3 owners. The separate five-formula z_np drawing
diagnostic gains +.00843. H1 is flat. [Record](../experiments/2026-11-29_c2-next_final-order.md)

Failure locus: implementation. The fixed-issuer point gate and correct-head preservation limit this endpoint.
The checkpoint misses +.010 W1. Its 19 displaced correct heads account for
11.72 of the 17.44 gross RR lost. The assay measures transfer of this
endpoint, with causal attribution to the objective or reader still open.

### 2026-12-05: 100% Zero-LightGBM Native SpecWorld Arm & 4-State Open-Support Posterior

Implemented `ProposalTape` -> `PurePhysicsJudge` (pluggable `JudgeRegistry` with live `SpecUni v30` & `URA v2.1` slots) -> calibrated 4-state `OpenSupportKeyPosterior` (`p_in_db`, `p_omitted_mass`, `p_absent_cov`, `p_absent_unwritten`, strictly summing to `1.0`, `0.0 ULP` DB invariance under unsupported writer appends, ZERO `lightgbm`/`s2`/`Arm1`/`Arm2`/`pc_sids`). On identical Legacy Union64 offers, the zero-LightGBM posterior beats `v13-v8contract` (`BMG 0.77620` vs `0.77121` full / `0.76669` matched; `W1 0.74593` vs `0.73980`; `W1 EnvNP 0.91433 [+0.0056,+0.0660]`; `W1 C3 0.64068` vs `0.58355`; `H1 0.53218`; `NP500 0.77979`). On 2-Pass Native Offers (`NP500` offer recall `0.988`), it beats `v13-v8contract` by `+0.01165` BMG (`0.76400` vs `0.75235`, `H1 0.54601`, `NP500 0.79997`, `NP500 wri@1 = 3.0%`). All three pure-physics SwapGuard gates pass (`Full Judge 0.68906/0.09363/0.15066`, `Learned Phys 0.68740/0.09732/0.13710`), matched c2-stripped `W1 C3/np (97q)` OOF improves `+0.30219` (`0.77989` vs `0.47770`), and cold `sys.modules['lightgbm'] = None` serving runs in `0.170 s` on `H1 (154q)`. [Record](../experiments/2026-12-05_specworld_native-zero-lgbm-arm.md)

Failure locus: inputs and Stage-1 coverage. Two concrete gaps remain vs the legacy LightGBM ceiling on `NP500` (`-0.034` to `-0.054`) and `W1 C2` (`-0.033`): (1) pure `IsomerBucketStore + SE3 + C1 v4` DB retrieval without running neural `S1U-v5` over full buckets reaches `88.9%/72.7%/85.2%` (`W1 C2/H1/NP500`), and the `14` newly rescued `>10ppm` NP500 native-only DB truths lack Stage-B GPU scores; (2) within-DB linear scoring trails non-linear `s2` (with `pc_sids`) by `~0.019` on `NP500` (`oracle_c = 0.8155` vs `0.8342`), while `H1` still loses `0.047` to cross-channel conflict (`wri@1 = 9.1%`). Scoring rescued DB rows + plugging in `SpecUni v30`/`URA v2.1` + tightening DB-present `P_absent` calibration directly address these gaps.

### 2026-12-06: Issuer v3.0 Unified Exact-Key Finalist Posterior & Oracle Ceiling Check

Oracle ceiling check (`mlq 33586`) on the `Equal-Evidence SA_wri` tape confirms huge Top-16/20 unified finalist headroom (`Oracle B`: `W1_All 0.90601`, `H1 0.83950`, `NP500 0.94689`, `BMG 0.91536`; mean `18.5–18.9` canonical keys), while fixing non-DB Rank-1 theft alone (`Oracle A`) recovers only `+0.0049` `H1` / `+0.0050` `NP500`. Implemented `UnifiedExactKeyIssuer` (`Issuer v3.0`): a convex sign-constrained listwise exact-key softmax over `{F_q, OUTSIDE_FINALISTS}` with unified DB scoring (`u_full + 0.55*u_phys` + `prior_trust`) and equal-evidence non-DB competition (5-fold from-scratch W1-OOF on `main` `54f9009d3`, `mlq 33607`, `336 s`, `3.13 GB` anon, ZERO `s2`/`pc_sids`/`in_library`/NIST/H2). Achieves **`H1 0.57054`** (`+0.03027` vs `v2.3` `0.54027`, `+0.01287` vs `v13` `0.55767`), **`BMG 0.74262`** (`+0.00098` vs `v2.3`), `W1_All 0.74408` (`+0.00337` vs `v13`, raw `W1_2750` `+0.00494` vs `.526` `v8`), `W1_C3 0.58583`, `NP500 0.79730`, and STRICT PASS on all 3 SwapGuard gates (`term_perm 0.07718`, `common_rho 0.08075 [429/500]`, `perm_c1_fp 0`, `db_perm 0.09731`, `u_phys_perm 0.09413`), with `protocol_panel` `timsTOF host_med = -0.00599 [-0.02912, +0.01844]` (`panel_gate_pass=false`). [Record](../experiments/2026-12-06_specworld_issuer-v3-exact-key-posterior.md)

Failure locus: implementation. Two concrete bottlenecks remain below the `W1 0.753+ / NP500 0.830+ / BMG 0.760+` target: (1) `FitGateV2Model` sets `fg_eff == 0.0` on `39/500` `NP500` queries (`< 1.0` on `101/500`), forcing `u_phys (0.681)` before the finalist posterior runs and costing `-0.032` vs `u_full + 0.65*u_phys = 0.83755`; (2) a linear exact-key softmax cannot capture the non-linear `sa_arbiter × jdiff × phys_gap` interactions needed to hold `v2.3`'s `W1_All 0.75293` and `EnvNP_DB 0.95159` simultaneously with the `+0.030` `H1` gain.

### 2026-12-06: Issuer v3.1 (`base4_only` FitGate + 2-Layer SiLU Residual MLP over `{F_q, OUTSIDE_FINALISTS}`)

Upgraded `Issuer v3.0` with (1) `base4_only` `FitGateV2Model` (`s1u_v5`, `e2e_v2`, `fwd6_expl`, `e2e_v10`, excluding domain-shifting `su31_ll_fwd`; lifts `NP500 mean_fg_eff` `0.860 -> 0.917`, `ctrl_q_lo=0.925` keeps `db_perm <= 0.100`) and (2) a 32-unit SiLU Residual MLP initialized at the exact convex `v3.0` optimum (`mlq 33610`, `385 s`, `2.91 GB` anon, 100% from-scratch 5-fold W1-OOF on `main` `54f9009d3`). Lifted `W1_All` to `0.74990` (`+0.00582` vs `v3.0`, `+0.00919` vs `v13`, raw `W1_2750 +0.01073` vs `.526` `v8`), `W1_C3` to `0.59714` (beating `v2.3` `0.59613`), and `NP500` to `0.80753` (`+0.01023` vs `v3.0`, `+0.00729` vs `v2.3`), with ALL 3 SwapGuard gates STRICT PASS (`term_perm 0.07781`, `common_rho 0.08075 [429/500]`, `perm_c1_fp 0`, `db_perm 0.09913`, `u_phys_perm 0.09413`), while `H1` moved from `0.57054` (`v3.0`) to `0.54309` (`21/154` non-DB R1 calls vs `12/154` in `v3.0`; `BMG 0.73949`). [Record](../experiments/2026-12-06_specworld_issuer-v3-exact-key-posterior.md)

Failure locus: training-signal. Because W1 has 42% C3 prevalence, the unconstrained Residual MLP learns to boost non-DB challengers on borderline queries (`W1_C3 +0.0113`), which transfers as extra non-DB Rank-1 theft on 100% DB-present OOD `H1` (`12 -> 21/154`). Restricting the non-linear residual to DB-vs-DB or training with OOD-calibrated non-DB prevalence is the direct path to holding `v3.0`'s `H1 0.571` together with `v3.1`'s `W1 0.750 / NP500 0.808+`.

### 2026-12-11: Supervise the missing event directly

[Corrected rival factorial](../experiments/2026-12-11_posterior_rival-attention.md) on 1,808 external training questions, 227 misses. The outside head improved Brier from .09198 to .07926 on the 1,012 development views but supplied no supported rank improvement. No adaptive search action was tested.

Failure locus: objective

### 2026-12-11: Avoid conditioning live training on successful search

[Outside head](../experiments/2026-12-11_v33_outside-mass.md) on the live physical representation. Checksummed manifests distinguish true misses from unlabelled serving bags. It passes numerical and gradient isolation checks, including a measured-pair training fixture. Joint training as a search policy still requires a prospective gain in discovery at fixed cost.

Failure locus: pending

### 2026-12-11: Test whether a bigger shortlist spends useful evidence

[Shortlist replay](../experiments/2026-12-11_discovery_shortlist.md) on 845 owners. All omitted candidates added under the existing scores recovered two of 24 and gained .000361. An oracle choosing the best subset of those rows could gain only .000567. Original search rank and score gaps cost omitted truths a median 4.848 logits. Widening training support or changing the evidence remains open.

Failure locus: inputs

### 2026-12-11: Widen training and test the paid insertion decision

[Broadening training](../experiments/2026-12-11_discovery_wide-rank.md) gave +.000809 [−.001472,+.003562] on 839 leave-library decisions. [The 5% mass rule](../experiments/2026-12-11_discovery_system-policy.md) admitted 8,404 new slots but no new correct answers on 845. [Historical four-class reweighting](../experiments/2026-12-11_board_target-premise.md) leaves at least .1550 total variation distance in public rank and miss probabilities at the point estimates.

Failure locus: inputs. The missing-answer probability, per-key rank within an expansion and the expected displacement of current keys need separate supervision.
