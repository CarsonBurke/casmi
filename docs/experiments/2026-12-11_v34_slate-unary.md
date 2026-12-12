---
date: 2026-12-11
line: v34
arm: slate-unary
status: completed
result: "261 near .86494 single, .91954 exchange. On 845 corrected RR25 .39778 vs .40317 balance, Δ−.00539 [−.01466,+.00433]. Original domains Δ−.00886 [−.01729,−.00035]."
topics: forward-model, training-recipe, shortlist, eval-protocol
code: scripts/v34/slate_unary.py
scratch: data/tmp/v34_slate_unary_20261211/
---

## 2026-12-11 · One physical score per candidate with invariant odds

[36979](2026-12-11_v34_slate-balance.md) found 90 of 3,499 duel means reverse when moving from directly signed balance edges to the full candidate projection. Shared intensity terms accounted for 109% of the squared shift with partial cancellation by unique terms. [The geometry audit](2026-12-11_v34_calibration-geometry.md) separately measured nonadditivity for ordinary conditional scores. No exact additive balance control appeared in records search. Does demanding a single physical score per candidate cost more discriminative information than it gains from avoiding rival-dependent distortions?

### 2026-12-11 · Protocol before fitting

Use the original [13,646 FoldA training pairs](2026-12-11_v33_response-balance.md) in local component folds 1–4 only. Preserve raw Forward as offset and the fixed preference penalty, binary loss, ridge and fourfold weight at similarity ≥.5. Define a 52-term candidate vector before seeing a rival. Keep the four global channels, 13 fragment evidence terms and 10 intensity terms with uniform and measured weights, plus predicted and square-root predicted intensity cosines. Restrict to that candidate's own usable matches. Estimate the shrinkage correction for centered intensity from that graph only. Train on coordinate differences divided by training RMS. Remove clipping of edge differences to keep one additive function per candidate. Retain existing bounded transforms of individual observations. Fit the same positive calibration multiplier procedure as [36885](2026-12-11_v34_slate-balance.md) using out-of-fold margins inside the four training folds.

Freeze coefficients and scalar before access to the 3,204 local diagnostic pairs. Recheck X-minus-Y on both acquisitions, strict exchange, tied single, both and log loss, for the 261 near pairs and all local diagnostic pairs. Use the [same fixed component bootstrap](2026-12-11_v33_physical-correction.md) for the paired single difference to balance, raw and conditional. Apply the existing train-only temperature to the balance loss control. These reused development pairs are separate from any protected reserve. No reserve access. Predict near single within .02 below balance, above raw and log loss below .36.

For all 84,107 acquisition–graph instances on [the signed projection](2026-12-11_v34_slate-inputs.md), reduce each observation once. Score raw plus additive correction with calibration, subtract the scan mean for the same gauge as [the pair model](2026-12-11_v34_slate-model.md), take the mean over acquisitions. Intercepts cancel between candidates on the same scan. With all slots on all scans, key odds are invariant under adding, deleting and permuting other candidates. Retain global evidence even on scans with no selected peaks. Issue only unary on the original domain assignment as the paired diagnostic and separately on the repaired domain assignment if available. Keep separate signed receipts for each. Issue no prior, source, formula, incumbent or selection information. The judge independently compares all 845 development owners with Direct and the original physical arms on the corresponding tape. Primary contrast unary minus balance on the original full offered support. Predict absolute change below .015 RR25. This tests the whole change to additive scoring. A difference cannot determine whether the loss of candidate pairing, conditioning, clipping or shrinkage matters most. Do not select or tune a model on this panel.

All through cpujob with two CPUs, one BLAS thread, no GPU. Fixtures 3G/38s, minimum imports .7 CPU-s/.2 GiB, forecast 2–7 CPU-s/.7 GiB. Training and local read 3G/39s. Analytic minimum one pass over 2.95M graph-conditioned peaks and five small convex fits, ~1.3 CPU-s/.4 GiB. Expect 2–9 CPU-s (.003 CPU-h) and .95 GiB RSS. Issuance per domain tape 2G/31s. Minimum ~.9 CPU-s/.4 GiB, one 208 MB physics read plus vector reductions and scoring over 3.25M individual graph-conditioned peaks. Predict 1–6 CPU-s (.002 CPU-h)/.8 GiB RSS. Only aggregate control results, weights and signed outputs retained.

### 2026-12-11 · Training and paired read

37041 passed five fixtures on intrinsic evidence, centered residual shrinkage, graph exchange, empty observations, rival deletion, training-only roles and additive scaling. 37046 consumed 1.56 CPU-s/.477 GiB RSS/.14 GB anonymous. [Model](../../data/tmp/v34_slate_unary_20261211/model.json) fd35dd07 fitted multiplier 2.95757. Weighted cross-fitted calibration loss .11623 → .09237. [Local read](../../data/tmp/v34_slate_unary_20261211/diagnostic.json) 55a97c7d. Raw pair margins matched 36804 exactly.

| Reader | Near single | Both | Exchange | Near log loss | All single |
|---|---:|---:|---:|---:|---:|
| Raw | .84004 | .69732 | .90421 | .51732 | .98034 |
| Conditional | .86494 | .74330 | .90421 | .31279 | .98393 |
| Balance with fitted scale | .87069 | .75479 | .89272 | .30079 | .98502 |
| Unary | .86494 | .73946 | .91954 | .29740 | .98377 |

Near single versus balance −.00575 [−.01685,+.00565], conditional .00000 [−.01550,+.01536], raw +.02490 [+.00549,+.04494]. Across 3,204 single versus balance −.00125 [−.00251,−.00015]. Assignment and single-query recognition differ. The training-only scalar for pair balance also reduces near log loss .37105 → .30079, preserving ranking.

Both signed grids are available. Run one issuance for both using 3G/2 CPUs/39s, zero GPU. Reuse all unary potentials on the 1,315 unchanged scans. Compute only 738 scan updates for the corrected tape. Minimum ~1.25 CPU-s/.5 GiB mapped, estimate 2–8 CPU-s (.003 CPU-h)/.95 GiB RSS. Updated fixtures use the previously declared allocation.

### 2026-12-11 · Issued before external read

37082 passed 20 combined checks, .93s pytest, .10 GB anonymous. 37086 [issued both](../../scripts/v34/slate_unary_issue.py) at 1.51 CPU-s/.469 GiB RSS and .14 GB anonymous. All 34,615 slots finite. [Original receipt](../../data/tmp/v34_slate_unary_20261211/receipt.json) 4abe4cee with physics 075fa050. [Repaired receipt](../../data/tmp/v34_slate_unary_20261211/domains/receipt.json) 2a52e37c with physics 22df6343. The [domain mapping](2026-12-11_v33_response-domains.md) required scoring 30,192 of 84,107 additional graph–scan slots. Of 14,279 affected keys, 14,197 changed by more than 1e−11. Mean absolute logit change .679 across all affected slots. The other 20,336 keys matched exactly. Issuance used the physical observations only.

### 2026-12-11 · Independent all-owner result

37110 [external judge](../../data/tmp/v34_slate_judge_20261211/domains.json) a9fda4e9. Technical support on 845 owners, exact weighted RR25 and 8,192 family draws. Unary .39679 versus balance .40565 on the original assignment, −.00886 [−.01729,−.00035]. Simultaneous interval over the complete menu [−.02644,+.00873]. The repaired instrument gives unary .39778 versus balance .40317, −.00539 [−.01466,+.00433]. Difference from its own original assignment +.00099 [−.00585,+.00879].

Corrected unary minus conditional −.02298 [−.03460,−.00920], simultaneous [−.04898,+.00302]. Versus raw +.01267 [−.00167,+.02837] and Direct −.38943 [−.41727,−.35932]. Restricting changes to strict slots gives unary minus balance −.00009 [−.00641,+.00567]. Among 496 timsTOF owners the unweighted difference to conditional is −.02692 [−.04249,−.01077]. Among 96 with complete strict timsTOF slates −.01371 [−.04658,+.01992].

The exact additive scorer reduces inference arithmetic and makes pair ordering invariant to rival membership. Its higher assignment point accuracy on the measured pairs did not transfer to higher full-slate RR25. The combined changes to intensity support, centering and clipping may have removed useful signal. Neither the isolated nomination reversals nor this linear control identify a gain from enforcing strict additivity. Keep ordinary conditional as the stronger physical point estimate. No release.
