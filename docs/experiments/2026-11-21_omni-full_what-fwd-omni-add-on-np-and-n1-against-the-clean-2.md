---
date: 2026-11-21
line: omni-full
arm: what-fwd-omni-add-on-np-and-n1-against-the-clean-2
status: legacy
result: fwd/omni add +.192 on np C2 once GUID removed (N2-g vs N1-g), +.001 with GUID; GUID is the prior route; clean inverse reads np C2 .13-.16 not .51; NP gain called spectral needs a -g twin
topics: omni, shortcut-leakage, catalogue-prior, inverse
parent: 2026-11-20: omni-full, an omni-centred readout in place of stage 2 (agent omni-full; branch omni-full off omni2 775258a; code `scripts/omni/readout.py`, `scripts/omni/interactions.py`, `casmi.omni.evaluate` channels and `build --all-formulas`; scratch `data/tmp/omnifull_20261120/`)
moved_from: ABLATIONS.md line 26203 at b2b89c7b
---
### 2026-11-21 · omni-full: what fwd/omni add on NP, and N1 against the clean inverse · results

Regime: strict HELD_EXCLUDE, bench v3 dev, stage 2's shortlist, out of fold over the truth-formula folds. Population: C1/C2 queries with the truth on the shortlist (np C2 113, np C1 40, pub C2 769, pub C1 136, e180 C2 517). Unscored because the truth is off the shortlist: e180 C2 19 queries, pub C2 10, np none. RR as in the pre-registration; intervals are 95% query bootstraps. Script `data/tmp/omnifull_20261120/npspec.py`, outputs `npspec/{report.json, queries.parquet, fullpool.parquet}`; the formula-scope check is `npspec_formula.py` → `npspec/formula_scope.parquet`. In this population omni untrained reads np C2 .276 [.211, .344], pub C2 .289, e180 C2 .771 [.742, .800]. That is about the roster's gap (.495 here against .468 at .276 / .744).

**(1) Why fwd/omni carry e180 but not NP**

| read | np C2 | pub C2 | e180 C2 | registered | verdict |
|---|---|---|---|---|---|
| omni by peak quartile (p1 / p2 / p3 / p4) | .25 / .20 / .35 / .27 | .30 / .31 / .28 / .28 | .70 / .65 / .79 / .81 | np p4 - p1 ≥ +.10 | miss (+.02) |
| e180 reweighted to the pool's peaks | .748 [.708, .782] | .709 | | ≥ .62 | hit (closes 5% of the gap) |
| omni by ana_s1 tercile (a1 / a2 / a3) | .25 / .27 / .41 (n 46 / 54 / 13) | .25 / .34 / .30 | .77 / .81 / .73 | np a3 - a1 ≥ +.10 | hit on the point (+.16; a3 is 13 queries, [.19, .64]) |
| e180 reweighted to ana_s1; jointly with peaks | .786; .763 | .769; .707 | | joint ≥ NP + .30 | hit (+.49) |
| omni's top rival on its failures: catalogued NP | .074 (94 failures) | .088 | .000 | ≥ .70 np, ≤ .50 e180 | miss on np |
| that rival's Tanimoto to the truth, median | .49 | .54 | .64 | within .05 across pools | miss: NP's rivals are *farther* |
| that rival has the truth's formula | .98 | .93 | .98 | | |

- Reading rule. Peak reweighting closes about 5% of the gap, far from half. NP's rivals are not closer: they sit .15 Tanimoto farther from the truth than e180's. The joint reweighting leaves +.49. Under the rule the cause is the forward models' domain, which was my lean.
- What "domain" can and cannot mean here (corrected after red team):
  - Chemistry and acquisition are perfectly confounded across pools. The truth is a catalogued NP (COCONUT or LOTUS) in 113/113 np C2, 768/769 pub C2 and 0/517 e180 C2 queries; np and pub are also both public-library acquisitions. pub is not chemically unlike np on this measure.
  - ana_s1 is the query's best library *spectral* similarity (`casmi.analogs`), so it tracks acquisition as much as chemistry. Its reweighting cannot split the two.
  - The rivals cannot split them either. Omni's top failure rivals are catalogued NPs 7-9% of the time, about the shortlist base rate of 11% in every pool.
  - Omni's and fwd-v2's training sets were not measured here, so "their training domain" is the reading rule's leftover category, not a tested cause.
  - So: not sparsity (pub, flat across peaks, still reads .709 when e180 is reweighted to its peaks) and not closer rivals. The cause is catalogued-NP chemistry, public acquisition, or both. Only a within-pool test separates them: omni's RR within pub by instrument and collision energy, or by the truth's similarity to omni's training structures.
  - The np peak test is weak by construction. The pooled quartile edges (27 / 83.5 / 260) are set by pub, and np and e180 sit mostly in p3/p4 (65% and 81%), so most of their gap in peaks falls inside bins. pub is the stronger evidence against sparsity.
  - 23 pub C2 queries have no omni spectra (omni .034). They are in pub's .289 (.296 without them) and missing from the peak table.
- Omni loses on NP to rivals it should separate. Its failures go to same-formula structures at median Tanimoto .49, and only 7% of those rivals are catalogued NPs. The shortlist offers NP-like rivals, but omni's ranking mostly does not prefer them.
- fwd/omni's contribution (N2 - N1 with GUID; N2-g - N1-g without; raw, then + 2q):

| cell | N2 - N1 | N2 - N1 + 2q | N2-g - N1-g | N2-g - N1-g + 2q |
|---|---|---|---|---|
| np C2 | +.001 [-.070, +.067] | +.009 | **+.192 [+.116, +.267]** | +.115 [+.045, +.184] |
| np C1 | +.100 [-.022, +.214] | +.028 | +.285 [+.173, +.411] | +.169 |
| pub C2 | +.137 [+.109, +.165] | +.104 | +.179 [+.151, +.206] | +.117 |
| pub C1 | +.057 [+.001, +.111] | | +.186 | |
| e180 C2 | +.242 [+.209, +.275] | +.096 | +.330 [+.297, +.364] | +.116 |

  - Registered "no NP bin above +.05", over N2 - N1 and N2-g - N1-g, raw and + 2q, by peak tercile (read by quartile instead). Miss:
    - N2 - N1: peak bin p4 +.066 [-.030, +.167]. Every other np C2 bin is within ±.02, except p1 at -.266 [-.501, -.048], which is 11 queries. By N1's top rival: catalogued NP +.041, not -.019; both straddle 0.
    - N2-g - N1-g: every np C2 bin is above +.05 (+.066, +.129, +.346, +.123), and both rival kinds are too (+.227, +.119). A plain miss.
  - Registered "every e180 bin positive". Hit: +.23 to +.28 across peak bins.
- **The real answer to the lead's question:** fwd/omni do add on NP once GUID is removed: +.192 on np C2, positive on the point in every peak bin and both rival kinds. Over N1 the net is +.001, but that is gains cancelling losses, not pure overlap. Per np C2 query, GUID's gain and fwd/omni's gain correlate at .33. On the 31 queries where fwd/omni gain more than .25 without GUID, N1 is already .78, and N2 still lifts them to .92 (+.14). On the other 82, N2 loses .05 against N1. So the spectral lever exists on an NP board: omni alone reads .28 there against .77 on e180, and still adds +.19 over a GUID-free inverse. On np it is largely masked by what GUID already credits. On pub it is not masked: fwd/omni add +.137 even with GUID present.

**(2) N1's .67 against the clean inverse's .51**

| step (np C2) | value | registered | verdict |
|---|---|---|---|
| a. best inverse channel over W1's whole pool | xe_mean .155; xe_max .125, joint_max .124, inv_max .054 | .40-.55 | miss |
| a'. same at formula scope (pool rows of the truth's formula) | joint_mean .152, xe_mean .160 | | |
| b. same over the shortlist; shortlist effect b - a | xe_mean .157, xe_max .129; +.00 to +.01 | +.05 to +.15 | miss |
| c. N1-g (INV + FORM, trained); readout effect | .158 [.107, .215]; +.001 | +.00 to +.08 | hit |
| d. N1 (INV + GUID + FORM); guided effect | .672 [.601, .743]; **+.514** | +.03 to +.12 | miss, by a factor of 4 |

- Other cells, N1-g → N1: np C1 .138 → .686, pub C2 .251 → .448, pub C1 .267 → .512, e180 C2 .489 → .618 (+.129, registered ≤ .03: miss). With + 2q, N1-g reads np C2 .589 and N1 .796. c2_q brings back most of the gap, as expected of the other prior-bearing family.
- **The .51 is not reproduced.** No raw inverse channel reads above .16 on np C2, whether over the whole pool, the shortlist or the truth's formula. The bench writers' scores in `inv_v3_frag` agree with the stored bench columns to the third decimal (xe_max .1291 against bench's .1291). On e180 C2 the inverse reads joint_mean .514 and xe_mean .479. So the lead's figures (.51 NP, .84 Enveda) are not this population's per-candidate inverse ranking of the truth on NP. e180's joint_mean .514 equals the .51 to two decimals, which may be the source. The definition has been asked.
- Follow-up after the lead's definition. The .51/.84 is bench's guard-clean refit inverse (f844f216, EMA 4805), standalone joint score over each bag's full truth-formula *catalogue*, on the np-series and enveda-series panels' dev bags (1,488 / 1,550). That differs from this cell in model, panel and candidate set.
  - The candidate set I can test (`npspec_catalogue.py` → `npspec/catalogue_scope.parquet`). Over the truth formula's catalogued keys only (PubChem/COCONUT/LOTUS/library, plus the truth), inv_v3 reads:
    - np C2 .30-.34 (xe_mean .337, joint_mean .324), against .13-.16 over all keys;
    - np C1 .29-.37;
    - pub C2 .50-.52;
    - e180 C2 .78-.80 (bench's .84).
  - Generated rivals are 88% of np's truth-formula keys (median 6,713 keys, 779 catalogued) and most of the gap.
  - The rest (.32 against .51 on np, .80 against .84 on e180) is model or panel. Bench has been asked to score its refit inverse on these queries' catalogue to separate the two.
  - Host: lazy scan, 49 CPU-s, 6.4 GB.
- Shortlist effect ≈ 0. Diagnosis: in this population the truth is on the shortlist by construction, and RR counts only rivals ranked above the truth (0 beyond rank 25). The rivals the shortlist cuts are ones stage 1 ranked low, and the inverse ranks them low too, so cutting them barely changes the truth's RR.
- **GUID's leak status.**
  - Guided rates (truth / other shortlist rows / rows outside the shortlist):
    - np C2 .89 / .62 / .19
    - np C1 .88 / .55 / .14
    - pub C2 .77 / .57 / .22
    - pub C1 .79 / .55 / .18
    - e180 C2 .26 / .41 / .07
  - Registered ≥ 2× on np/pub C1/C2. Against shortlist rivals this is a miss (1.4-1.6×). Against the pool outside the shortlist it is a hit (3.5-6.3×). The readout also reads the continuous features (guided_sim, guided_routes, seed literature), which explains how a 1.4× rate gap is worth +.51.
  - Not a structure leak:
    - By construction, guided references are the query's own stage-1 out-of-fold top candidates, never the truth.
    - Empirically, on e180 the truth is a guided product *less* often than its rivals (.26 against .41). A truth leak would favour the truth on every pool.
  - The asymmetry fits a prior component. Stage 1 reads the prior, which favours catalogued molecules: np/pub truths are catalogued NPs (113/113, 768/769), e180's are not (0/517). Guided generation seeds from what stage 1 likes, so it regenerates np/pub truths more than e180's.
  - It is not all prior, though (red team). GUID still adds +.129 on e180 C2, where the truth is uncatalogued and guided *less* often than its rivals. It also survives c2's q, which carries a prior: N1 + 2q - N1-g + 2q is +.207 on np C2. So GUID carries stage 1's judgment, its spectral channels included, with the split unmeasured. The addendum below measures it: over INV + PRIOR, GUID adds nothing on any pool (np C2 -.003, e180 -.017). It is the prior route after all, e180 included.
- Registered rule triggered (N1-g .158 ≤ .60). Every INV-built number on np carries the guided prior route. The numbers are not inflated against a board where the prior is legitimate, since stage 1 is out of fold and serves the same way. What is wrong is attributing them to the inverse:
  - On np C2 the inverse is worth about .16, and guided generation about .51. Per the addendum, all of that .51 is the prior: the explicit prior gives .67 over the inverse, and GUID adds nothing on top of it.
  - In the nested leakage bound, every arm that reads INV needs a -g twin before its NP gain can be called spectral.
- **Rule (adopted with the lead, 2026-11-21): any NP gain called spectral needs its -g twin.** An arm that reads INV is compared with its twin without GUID, or a gain is credited to spectra only when its twin shows it too. GUID is the prior route (addendum below), so an INV arm's NP gain over a prior-free baseline is otherwise prior.
- Correction to (1) (see the chemistry-or-acquisition entry): np's query spectra are Enveda timsTOF acquisitions like e180's, not public ones. The confound named above is between catalogued-NP chemistry and the Enveda lab/instrument on one side, and public acquisition on the other. np shares e180's acquisition.

**Host cost.**
- N1-g fit: 558 CPU-s, 1.48 GB peak. N2-g fit: 1,305 CPU-s, 2.92 GB.
- npspec: wall 45 s, 105 CPU-s, 10.8 GB peak RSS, 2.58 GB read.
- formula-scope check: 71 CPU-s, 10.5 GB.
- Registered price: two fits at about 1,000 CPU-s and 4 GB each, which holds on CPU. The script's memory was not priced, and the full-pool scan's peak exceeded the 8 GB report line. It was flagged to the lead.
- GPU: none.

