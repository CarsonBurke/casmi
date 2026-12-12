---
date: 2026-12-12
line: discovery
arm: observed-internal-loss
status: completed
result: "39802/03. Products complete minus repeat +.00724 on 1,438 prospective (.72645 vs .71921, simultaneous 95% [−.00233,.01681]), −.00682 on 845 historical (.48042 vs .48724 [−.02312,.00948]). Erasing internal evidence costs .01667/.02248, while same-formula equal K1 and K2 peak support preference fell .00625/.00613."
topics: inverse, architecture, eval-protocol, dev-panels, formula-adduct, training-recipe
code: scripts/discovery/observed_event_direct.py, scripts/discovery/observed_internal_loss_grade.py
scratch: data/tmp/discovery_observed_event_20261212/internal_loss_issue/
---

## 2026-12-12 · Does the internal transition likelihood help on competing formulas?

Searching internal-loss, 39253 and 39717 located the [internal loss design and profile](2026-12-12_discovery_internal-loss.md), [earlier ladder comparison](2026-12-12_discovery_trajectory-ladder.md), [changed admission](2026-12-12_discovery_trajectory-ladder-raw.md), [39665 projection and 39675 profile](2026-12-12_discovery_path-ladder-table.md) and [39666 raw replay](2026-12-12_discovery_observed-acquisition.md). Search for pair_exposure returned no direct comparison. A charged fragment may lose a recognizable neutral group without either endpoint matching an intact branch. The likelihood must discriminate that direction against the same competing formulas, and a common mass gap or a highly redundant drawing may also pay for the same observation.

Use 39724 fit `d0b630e9f00c8b49e6bcb35b3ee2bdd49b482b46ee63df8e26cb4f5902045140`, fixed endpoints and offsets of 39666. Freeze both raw menus full and products × all 845 historical and 1,438 prospective owners before any label attachment. Verify that the repeat effect is identical bitwise to 39322 on all four before opening the development grades, then verify repeat credit, first-boundary hazard and paired baseline, families, answers and population digests. No protected roles, holdout or test grading. Retain all misses at zero, including historical masked C3. The reader inherits [38515 negative support](2026-12-12_discovery_fit-prior-exposure.md).

Primary products complete minus repeat, with full as the other exposure policy. Among new fits compare complete with conditioning alone, detection alone and public-offset training. Using the same complete checkpoint compare to reversal, internal-only channels and erased transitions. The internal intervention suppresses the first three entries of each hydrogen-shift quartet, preserving internal witnesses and the final four features. Include internal minus erased to separate the direct transition features from the rest. Retain all 44 standard contrasts plus condition, detection and public vs repeat and internal vs erased on both policies, 52 simultaneous comparisons by 8,192 family resamples per role. Weight historical RR@25 .85 members and .15 masked. Report retained NLL split by formula and structure, first-place gains and losses across formulas, and descriptive heavy550_notwin, C2 NP, np250, Enveda, acquisition and exposure strata.

The parent predicts .725 and .498 products vs repeat .71921 and .48724. I expect .723 and .492, gain .004 and .005, with complete versus reversed +.010 and +.011. I expect internal vs erased to retain at least half the gain over erased. On heavy expect .510 and a smaller formula NLL than 1.832. If the extra matches mainly repeat direct signals, removing the raw channels may erase or reverse any improvement.

Use mlq priority 2 gpuscope, 2 CPUs, 4 GiB host and 5 GiB device, 35s. Forecast 17–26 GPU-s, .006 CPU-h, 3.4 GiB RSS, 2.5 anonymous, 2.6 reserved device. Floor 39666 at 14.52 CPU-s, 3.27 GiB RSS, 2.29 anonymous and 1.77 reserved plus two responses, count and moment staging and four 8 µs per B128 gathers from 39675. CPU fixtures 2 CPUs 3 GiB 28s .002 CPU-h .7 anonymous vs .45 imports. Two independent grades 2 CPUs 5 GiB 46s each, .006 CPU-h 3.2 GiB RSS / 1.6 anonymous vs 39687/88 at 13.43–15.06 CPU-s, 3.05 RSS and 1.42 anonymous plus 12 extra contrasts.

### 2026-12-12 · Signed effects and additional mechanism check before grades

[39755](../../data/tmp/discovery_observed_event_20261212/internal_loss_issue/issue/receipt.json) froze all four menus at `430e5a8d448bfc64a659e57a38ac71d125f0e542e607b2c44e8ee1d31446b020`. 22.68 CPU-s, 3.11 GiB RSS, 2.21 anonymous, .988 allocated / 1.861 reserved device. Cold pass 5.12s, other passes 2.97–3.06s. Different policy batching on 88,947 and 146,790 shared offers changed ≤7 positions per arm and role with absolute deviation ≤.00001097 and RMS ≤3.87e−8. The independent identical-policy repeat gate remains exact.

Searching direct coverage located 39253's exact direct peak mask comparison. Repeat the owner-weighted pair test with half-credit for numerical ties on both raw policies, using the signed assignments. Add a stricter cell with both the one-cut and two-cut 96-bit support masks equal separately, and a same-formula subset. Count occupied oriented cuts from the signed internal channels 3,7,…,27, including repeated cuts. This is a model opportunity count, not a count of unique ion pairs. Inspect sparse direct truth coverage (≤2 K1 peaks) with ≥2 occupied cut sides, no witnesses, and the complement. Predict complete > repeat by .003 in preference against same-direct-mask rivals and positive under the stricter control. Descriptive only. The additional read uses one replay of observed_physical_resolve per role, one pass through K1 and K2 hit indices and a scan of 47–52 MB of ladder payloads. Forecast 2–5 extra CPU-s and ≤2.2 GiB anonymous / 3.6 GiB RSS, unchanged grade caps. No further GPU scoring.

### 2026-12-12 · The fitted reader depends on the witnessed direction

[39802 prospective](../../data/tmp/discovery_observed_event_20261212/internal_loss_issue/prospective_grade.json) `2cc3afe1` and [39803 historical](../../data/tmp/discovery_observed_event_20261212/internal_loss_issue/history_grade.json) `816278cd`. All four repeat tensors matched 39322 bitwise before label attachment. Paired, hazard and repeat grade checks passed. 17.35/18.11 CPU-s, 3.01/3.13 GiB RSS and 1.43/1.49 anonymous, respectively. 19,785,349 bytes including grades. 39794 and 39800 passed six fixtures including the restored 96-bit masks, repeated peaks and occupied sides, owner weighting and numerical ties, first decisions across formulas, role and pin checks, and comparisons. Peak .60 GiB anonymous.

|Raw RR@25|Repeat|Condition|Detection|Complete|Public|Reversed|Internal|Erased|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Prospective products|.71921|.72326|.72067|.72645|.72328|.70742|.72120|.70978|
|Prospective full|.71507|.71824|.71618|.72238|.71850|.70414|.71666|.70419|
|History products weighted|.48724|.48395|.48094|.48042|.48233|.47607|.47592|.45794|
|History full weighted|.48643|.48413|.48233|.48175|.48457|.47803|.47896|.46052|

The following intervals are simultaneous family 95% across 52 contrasts within each role. Primary pointwise products intervals were [.00119,.01331] and [−.01608,.00354]. The historical products forecast missed by −.01158. All 238 historical C3 answers remained absent. Different menus retained 1,233 products and 1,226 full prospective answers, 519 and 517 historical.

|Difference|Prospective|Historical|
|---|---:|---:|
|Full complete − repeat|+.00731 [−.00255,.01718]|−.00468 [−.02175,.01238]|
|Products complete − repeat|+.00724 [−.00233,.01681]|−.00682 [−.02312,.00948]|
|Products complete − condition|+.00319 [−.00514,.01152]|−.00353 [−.01786,.01080]|
|Products complete − detection|+.00578 [−.00131,.01287]|−.00052 [−.01505,.01401]|
|Products complete − public|+.00316 [−.00221,.00854]|−.00191 [−.01088,.00705]|
|Products complete − reversed|+.01903 [.00801,.03004]|+.00435 [−.01037,.01906]|
|Products complete − internal|+.00525 [−.00111,.01160]|+.00450 [−.00753,.01654]|
|Products complete − erased|+.01667 [.00575,.02760]|+.02248 [.00235,.04261]|
|Products internal − erased|+.01143 [.00128,.02157]|+.01798 [.00030,.03566]|

Internal-only retained 69% and 80% of the point gain over erasing. Full also showed positive internal over erased, +.01248 [.00204,.02292] and +.01843 [.00066,.03621]. Reversal changing the chemistry associated with each directed loss cost .01824 [.00692,.02956] on prospective full and .00372 [−.01374,.02117] historical. Erasure and reversal can give inputs unlike training. They show reliance within the fitted mechanism. The separately trained repeat comparison remains uncertain after simultaneous adjustment.

### 2026-12-12 · Fewer large errors in the prospective panel

Products repeat → complete. Prospective first-place rescues/losses 33/21 including 2/1 across formulas, historical 8/16 including 2/2. Thus 11 of 12 net gains and all eight net losses concern the choice within a formula. Prospective retained formula NLL .14538 → .10232, structure .81606 → .78774. Historical .69953 → .75534 and 1.85478 → 1.82213. Full prospective formula .19893 → .13193 and structure .79752 → .76898. Full historical .68468 → .68209 and 1.73304 → 1.70606.

|Products cell|Owners|Repeat|Condition|Complete|Formula NLL repeat → complete|
|---|---:|---:|---:|---:|---:|
|Historical heavy550_notwin|79|.48976|.51227|.49572|1.8323 → 2.2842|
|Historical C2 NP|381|.49701|.49982|.49019|.9375 → .9745|
|Historical np250|99|.63277|.60878|.61934|.3873 → .6313|
|Historical low literature NP|79|.42260|.42412|.40881|.7647 → 1.0580|
|Historical high literature NP|349|.52423|.52454|.51775|.9686 → 1.0267|
|Historical outside incumbent family exposure|656|.42299|.42491|.42123|.7207 → .7391|
|Prospective FIT clear|1,433|.71879|.72285|.72584|.1460 → .1027|
|Prospective training and v13 clear|1,367|.72157|.72587|.72833|.1153 → .0924|

Exposure rows are unweighted sensitivity checks. Full on the latter two subsets gave .71463 → .72176 and .71676 → .72421, with historical outside .42301 → .42090. Prospective products improved on all four sources. Enveda-180 .81469 → .82185, Enveda NP examples .66123 → .66534, GNPS .64885 → .65670 and MassBank .59757 → .60459. Heavy gains were smaller than forecast and reversed on full (.47738 → .46999). Four heavy formula errors grew by >5 nats on products and one shrank as much, with heavy formula NLL under condition-only 1.8058. Separate calibration of formula odds deserves attention.

### 2026-12-12 · The hardest equal-coverage comparisons

Owner-averaged preference for the answer over a rival on products, descriptive and conditional on having a rival in that cell. K1 and K2 equality means the two masks match separately. It fixes the measured peaks while leaving predicted intensities, residuals, multiplicities and chemical assignments free to differ.

|Cell|Owners|Pairs|Repeat|Condition|Complete|Reversed|Internal|Erased|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Prospective K1 equal|757|7,672|.89859|.90105|.89922|.88680|.89559|.88949|
|Prospective K1 different|1,231|148,919|.98920|.98977|.99039|.98898|.98997|.98830|
|Prospective K1 and K2 equal|420|1,616|.88511|.88926|.87886|.87830|.87606|.87652|
|Prospective both and formula equal|420|1,434|.88431|.88844|.87807|.87751|.87527|.87573|
|History K1 equal|357|4,964|.85504|.85475|.84765|.84985|.85182|.84417|
|History K1 different|517|60,949|.96314|.96368|.96180|.96589|.95972|.95322|
|History K1 and K2 equal|227|1,266|.82590|.82366|.82130|.82139|.81990|.82016|
|History both and formula equal|226|1,045|.82794|.82687|.82181|.82350|.82090|.82354|

I expected a consistent .003 increase for equal K1. Instead prospective preference grew only .00063 and history fell .00738. With both masks and formula fixed the increments were −.00625 and −.00613. On full under the latter restriction the corresponding changes were .88331 → .87680 and .82099 → .82105. The direction advantage on prospective products fell from .01242 to .00056 after additionally requiring equal K2 support. This suggests some of what the reader extracts from transitions may already be visible via two-cut assignments.

On sparse direct truths with multiple occupied sides, products RR .47526 → .52642 (47 prospective) and .39061 → .41268 (52 historical). Reversal reached .53940 and .40629, respectively. A directional interpretation of that gain would be premature. No occupied internal side at all occurred on only 16 and seven retained answers. The other 1,170 and 460 with witnesses changed .85540 → .86239 and .70312 → .69003. The result motivates testing explicit preference within matched one-cut and two-cut masks, and retaining individual parent–daughter paths across observations before pooling. The existing summaries compress multiple explanations to one activation per cut side.
