---
date: 2026-11-26
line: forward-v3
arm: continuation-ablation
status: completed
result: Peak + isotope reaches 64.79% on 1,548 clean W1 pairs with NP500 perm .09565 and Spearman .20000. Molecule gate .11178 perm fails. Native peak H1 .20295 and clean_z C3 fusion +.02572. No arm clears 68%.
topics: forward-model, architecture, eval-protocol, shortcut-leakage, training-recipe, speed
code: scripts/forward_v3/train.py
scratch: data/tmp/forward_v31_20261126
---

## 2026-11-26 · Duration, noise gate and isotope support

The guarded three-pass Forward-v3 won .62048 on the 1,548 independently cleared W1 pairs, versus .60562 for PathIon-v3 and .70220 for legacy Fwd-v2. Its NP500 permutation controls were .08679 MRR@25 and .15410 median Spearman. The historical Fwd-v2 fixed-pair reader uses monoisotopic windows. The 319.1M W1 isotope-aware edges are the packer's size census; Forward-v3 scored 142.8M native monoisotopic edges on that same roster. An isotope-aware contrast extends the tested operator. The existing controlled test does not estimate how much of the accuracy gap is due to any single training choice.

**Continuation and matched gate.** Start both arms from the same independently audited three-pass Forward-v3 endpoint. Reset AdamW and EMA together, keep all physical admission, fragment/graph geometry, intensity, CE dropout and LR recipe fixed, and run nine further complete passes in the same fixed shuffled order. The peak arm keeps the fitted 14-feature observation gate. The molecule arm replaces it with the native molecule-conditioned gate at constant initial logit corresponding to noise probability .47, close to the parent's final fit-window mean. Initialize only that new head; the entire shared trunk and measurement model load exactly. Both compete on the same monoisotopic held operator. The duration contrast measures continuation from the terminal EMA, including the optimizer reset. It does not compare cold three- and twelve-pass schedules.

**Isotope contrast.** Hold weights, acquisition, learned noise and candidate tiles constant. Attach the existing physical M+1/M+2 hypothesis groups with correct carrier and normalized redistribution of each parent ion's mass. Compare the native and isotope operators on the same continuation checkpoint. This isolates the score operator. An inference-only contrast gives no evidence about isotope-trained parameter quality. Report the control endpoint separately from the continuation treatments. The independent C3 read has its own exposure and candidate-pool record.

**Prediction and gates.** Longer peak training can improve W1 clean pairs without losing the permutation controls. A molecule gate can raise pair score by adjusting the explained mass budget, with a risk of retaining ranking under permutation. Isotope support should first improve matched H1 Na/Cl likelihood margins and may be neutral if isotope peaks were already explained by other legal ions. Require independently permuted NP500 K64 MRR@25 ≤.100 with and without frozen tail and common-row median Spearman ≤.25. Report W1 pairs against .68 and .70220, W1 disjoint full_2q and fixed-v7 fusion, native NP500 K128 plus v7, and H1 heavy/Na/Cl on the same identities. No coefficient search or held-directed training changes. No promotion from a shortcut failure or a result confined to non-primary transfer panels.

**Cost forecast.** Each continuation is 7,308 updates over 14,415,282 physical draws. Three-pass measured application wall was 303.5 s, with 87.18 ms median captured update under shared load and 39.55 ms in the warm profiling run. Peak continuation floor about 290 useful GPU-s, expected 650–980 s wall and 2.5–3.5 GiB anonymous, with 5.5 GiB host and 8.75 GiB GPU declarations at four slots. Molecule removes the per-peak feature transfer; predict 550–950 s wall, same resource declarations for the first run and an analytic floor near 240 GPU-s. Allow 1,200 s each including compile misses and shared I/O. Held native five-lane floor about 175 s scoring and known 377 s total on the same model capacity. Keep 6 GiB host, 8 GiB GPU and 1,050 s until the new head/geometry is measured. Isotope capacity and cost will be specified before its launch. CPU verification tests and manifest reads cost .002–.015 CPU-h (floor .001), below 1.4 GiB anonymous, two slots with 2.5 GiB cap.

[Parent fit and controls](2026-11-26_forward-v3_guarded-full-model.md) · [Legacy matched ion support](2026-11-26_frag-physics_equal-support.md)

### Admission and isotope read forecast

CPU 27146 passed nine focused tests and reopened the sealed epoch and exact three-pass parent. Peak fit, monoisotopic score and report are 27149 → 27150 → 27151. Molecule fit, score and report are 27152 → 27153 → 27154. Both fits depend on 27146. Only the new molecule head is initialized. The tested fused scorer equals the direct monoisotopic reference for both noise gates.

The isotope operator uses the existing signed isotope-aware tile capacities without reshaping the graph or changing the scan. It computes the same per-column carrier masses and precursor-conditioned isotope probabilities as the native isotope geometry, fixes transmission at unit, and normalizes represented isotopologues per parent ion. A CPU chlorine fixture checked M+2 peak likelihood, mass conservation, finite gradients and agreement with independent abundance convolution. Apply it to the continued peak endpoint under the same five held lanes and strict gates. Score cost forecast 390–950 s including shape compilation, floor about 200 direct GPU-s, 3.9–5.2 GiB host anonymous and 4–7.5 GiB device. Declare 6.5 GiB host, 9 GiB GPU, four slots and a 1,200 s cap. This is an inference-only isotope intervention.

Isotope scoring 27156 uses the sealed peak continuation 27149. Report 27158 checks the same promotion gates with no weights updated. The independent writer K16 plan is in the separate C3 record.

While the continuations await a shared lease, run the paired isotope read on the three-pass parent's full signed H1 panel. This verifies isotope scoring on 255,562 real candidate–scan instances and measures the short-dose H1 counterfactual. The native parent took 76.85 s with 2.15 GiB Torch reserve on these exact inputs. With three isotope rows per ion term, estimate 65–210 s and 2.1–4.5 GiB device, floor 23 GPU-s. Declare 4.5 GiB host, 5.75 GiB device, three slots and a 300 s cap. The score-only check feeds no result back into the continuation fits.

Job 27178 is the H1 parent isotope read. On an archival CPU join by panel, bag and both exact drawing identities, 693 of the 1,548 clean W1 pairs have equal truth/rival occupied masks under both archived Fwd-v2 and Omni. The three-pass parent is .58369 there versus .69841 Fwd-v2 and .59524 PathIon-v3. Its gap to legacy is 11.47 percentage points in that subset versus 8.17 overall. On the 188 heavy W1 pairs it is .44947 versus .61702. This comparison indicates that additional occupied peaks alone are unlikely to repair the whole deficit. The subset is defined by archival masks, so it does not isolate the intervention's causal effect.

### Three-pass H1 isotope control

GPU 27178 sealed all 19,703 H1 candidate rows and 255,562 physical instances. Counts equal the signed 63,858,688 isotope edges with zero edge or hit overflows. Scoring took 85.36 s with 1.99 GiB peak Torch reserve and 2.23 GiB peak job anonymous memory. The same checkpoint under the new operator changed zero of 57 independently clean truth/rival wins, including all 40 heavy, 16 sodium and 9 chloride pairs. H1 K128 standalone MRR .15428 → .15202 overall, .04530 → .04533 heavy, .11069 → .11256 sodium and .02280 → .02280 chloride. Fixed v7 fusion moved .21200 → .21307 overall. This weighs against isotope support alone explaining the legacy H1 pair advantage. It applies to inference on the short-dose, monoisotopically trained model. See `parent-h1-isotope/h1-comparison.json` and `parent_h1_read.py` under the experiment scratch.

The same-row isotope comparison changed likelihood by more than 1e-7 on 19,687 of 19,703 rows. Median absolute change was .55260 nats in the native accumulated row score. Mean explained intensity increased .00924 while mean row log likelihood fell .64769. The control therefore exercised a consequential redistribution despite unchanged pair decisions.

### Continuation fit receipts

An independent review checked the molecule-head gradients, parent lineage, tape order, AdamW and EMA and the strict held command lines. The held reader now rechecks the emitted schedule digest. Both continuation schedules have the same digest `1dcde8be05a060ba20ab5b9ec6784130990c2136fb2501a5a179b8aecebaeca7`.

Molecule gate job 27152 completed 14,415,282 accepted draws across nine exact passes, 7,308 AdamW and EMA updates with 139 parameter states, 519.38 s fit wall, 5.70 GiB Torch reserve, 2.73 GiB peak anonymous and 58.80 ms median captured update under shared load. Final scan-weighted NLL .62767 and explained .73553, versus continuation pass one .94427 and .73207. Checkpoint `runs/forward/v31-molecule-long/ema_fixed.pt`, SHA256 `832ac84db57a9fd6de3cdda043271756fd502a50523b5c596e34930b1688aa92`.

Peak gate job 27149 completed 14,415,282 accepted draws across nine exact passes, 7,308 AdamW and EMA updates with 155 parameter states, 677.99 s fit wall, 6.82 GiB Torch reserve, 2.52 GiB peak anonymous and 86.79 ms median captured update under shared load. Final scan-weighted NLL .35590 and explained .72952, versus continuation pass one .67876 and .72609. Checkpoint `runs/forward/v31-peak-long/ema_fixed.pt`, SHA256 `7c5cc914e135e3cb476a528bd515e69d4d826f0332e84365416e531b62901eca`. Both checkpoint receipts bind the same physical epoch, source weights and inherited corpus audit.

Before the native held jobs started, their admission VRAM declarations were reduced to 5.25 GiB on the same queue. The exact native five-lane parent observed 3.32 GiB maximum Torch reserve, and the continued native peak K16 job observed 2.50 GiB. The candidate/scan capacities are fixed, and the molecule gate drops the peak feature inputs. The 6 GiB host cap, commands, identities and priorities stay the same. The isotope continuation retains its separate original declaration pending all five physical lanes.

The same admission audit later reduced the queued isotope score to 7.5 GiB VRAM. The 1.99 GiB H1 isotope control exercised the same per-tile isotope row capacity as W1. The largest other panel adds 9.1% to that row capacity, and all five share the same underlying signed edge allocations used for the measured native read. The host and time declarations retain their original margins.

### Native peak continuation

Jobs 27150/27151 sealed the native peak read. The W1 clean pair win rate is .64244, up .02196 versus the three-pass parent (family-paired 95% interval [−.00535, +.04815]). It exceeds PathIon-v3 by .03682 [.00852, .06357] and trails Fwd-v2 by .05975 [−.08721, −.03432]. Both shortcut metrics pass at .09436 permutation MRR with or without the tail and .20706 median Spearman across 416 right/perm-overlap queries. NP500 K128 standalone improves .55990 to .57800. Fixed v7 fusion changes .62375 to .63082 and archived RAG-v7 fusion changes .63407 to .64205. The original parent had reached .64602 on the RAG-v7 fusion. On W1 disjoint_1713 fixed fusion with full_2q changes .58520 to .58100, while fixed no-library v7 fusion changes .32839 to .33057.

H1 K128 native MRR is .20295 overall, .09971 heavy, .12205 sodium and .06000 chloride, versus legacy LL .16695, .03581, .07693 and .02500 on the same cutoff. The fixed v7 fusion is .22059 overall versus .21063 v7 alone. Clean-pair wins are 31/57 overall, 20/40 heavy, 12/16 sodium and 3/9 chloride versus legacy 32/57, 23/40, 10/16 and 4/9. The short-to-long peak changes were +.19298 overall [.05357, .33929], +.22500 heavy [.05125, .39474], +.31250 sodium [.06667, .56250] and .00000 chloride [−.33333, .33333]. Exact pair-control joins use both endpoint drawing IDs and fixed family components in `compare_clean_pairs.py`.

The clean C3 K16 read uses the same continued peak checkpoint. Fixed writer fusion improves clean_z .06146 to .08718 (+.02572 [.01657, .03563]) and NP500 .17172 to .18360 (+.01187 [−.00222, +.02654]). Pure Forward-v3.1 scores .09383 on clean_z. Hard natural products in clean_z still reach just 15/204 truths and score .04367 after fusion, versus .05233 on the parent fusion. See the separately sealed C3 record.

### Native molecule continuation

Jobs 27153/27154 sealed the molecule read. W1 wins .64729, +.04167 [.01453, .06856] against PathIon-v3 and −.05491 [−.08125, −.03116] against Fwd-v2. This arm fails the permutation MRR gate at .11178 for both pure and frozen-tail scores. Median right/perm Spearman is .21715 on the same 416 overlap queries. Its H1 standalone MRR is .16240 overall, .04896 heavy, .09903 sodium and .01693 chloride. Clean pair wins are 28/57 overall, 17/40 heavy, 12/16 sodium and 3/9 chloride. The fixed H1 v7 fusion is .21582 overall.

NP500 K128 standalone .57281 and fixed v7 .62375 → .63133, with archived RAG-v7 .63407 → .64686. W1 disjoint_1713 fixed full_2q fusion .58520 → .58186 and no-library v7 .32839 → .33264. The archived RAG fusion gain leaves the permutation veto in force.

Both native held reads kept 1,750,180 physical instances with zero edge or hit overflows. Peak panel clocks sum to 183.04 s with 3.22 GiB peak Torch reserve. Molecule panel clocks sum to 398.86 s including cold compilation of its changed head, with 3.21 GiB peak reserve.

Final CPU fixture rerun 27222 passed all 12 Forward-v3-specific tests via `python -m pytest` (train, isotope, C3, report and peak features), with .62 GiB peak anonymous. The module invocation keeps the repository root on the import path for the `scripts` namespace.

### Isotope scoring on the continued peak endpoint

Jobs 27156/27158 sealed the inference-only isotope contrast. All 1,750,180 physical instances stayed in the denominator. The five panels realized exactly 574,402,263 signed isotope edges with zero edge or hit overflows. Panel clocks total 454.29 s, with 3.23 GiB peak Torch reserve and 3.84 GiB peak anonymous. Compilation, contention and host admission differed between jobs, so the isolated elapsed figures do not estimate an isotope speed ratio.

On W1, isotope scoring raises the continued native peak pair rate by .00549 [−.00383, +.01477] to .64793. The difference over PathIon-v3 is +.04231 [.01437, .06899], with a −.05426 [−.08092, −.02921] gap to Fwd-v2. The molecule head's direct W1 difference over native peak is +.00484 [−.01589, +.02517]. Both comparisons use the same 1,548 pair identities and 1,314 family components.

Isotope NP500 permutation MRR is .09565 with or without the tail and median Spearman .20000 across 419 overlap queries. Standalone K128 MRR is .57769. Fixed fusion improves no-library v7 .62375 → .63315 (+.00940 [.00158, .01750]) and archived RAG v7 .63407 → .64407 (+.01000 [.00043, .01997]). On W1 disjoint_1713, fixed fusion improves no-library v7 .32839 → .33098 and reduces frozen full_2q .58520 → .58120.

H1 isotope standalone MRR .20163 overall, .09719 heavy, .10478 sodium and .06000 chloride. Fixed v7 fusion .22099 overall against .21063 v7 alone. Clean pairs 30/57 overall, 21/40 heavy, 10/16 sodium and 3/9 chloride. The equal-weight native-to-isotope changes are −.01754 overall, +.02500 heavy, −.12500 sodium and .00000 chloride. At fixed weights, isotope support gives a small W1 point increase and a mixed H1 comparison. Only forward inference was changed. The fit never learned an isotope-aware weighting law.

### Promotion decision

No tested arm reaches 68% on W1 or improves fixed full_2q transfer on the frozen disjoint slate. The molecule head fails the permutation veto. The longest peak fit reduces scan NLL and yields clear H1 and clean_z K16 gains. It remains an informative independent scorer for those panels. The evidence leaves an Engine B replacement and a synthetic-spectrum teacher unqualified. A teacher test would require a separate structure-family-held synthetic-to-real transfer read.

[Native peak report](../../data/tmp/forward_v31_20261126/peak-mono-report/report.json) · [Molecule-gate report](../../data/tmp/forward_v31_20261126/molecule-mono-report/report.json) · [Isotope report](../../data/tmp/forward_v31_20261126/peak-isotope-report/report.json) · [C3 K16 record](2026-11-26_forward-v3_c3-k16.md)
