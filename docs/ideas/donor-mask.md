---
idea: donor-mask
title: Train on blind catalogue deletions with generated competitors
status: building
since: 2026-12-12
pitch: Treat catalogue availability as an independent intervention so the same chemistry can be both listed and generated in the spectral reader's training decisions.
---

# Train on blind catalogue deletions with generated competitors

## Claim

A reader should be able to prefer an unseen but physically better explanation to a strong database match. Expose it to the same measurements under a balanced design of blind availability changes. Rebuild nominations from what is left. Allow any molecule to enter through local edits regardless of where its name came from. Every deletion removes a genuine competitor, and each highest-ranked answer becomes a possible omission by exactly the same law. Share graph and spectral work across interventions without sharing information across their decision contexts. Estimate the conditional odds of winning on a live slate and of reaching an unavailable structure through a real proposal. A fixed source reweighting becomes one restricted version of this model.

## Attempts

### 2026-12-12: Blind H-move coverage

[Masked rivals](../experiments/2026-12-12_discovery_rival-mask.md) starts from actual FIT nominees and deletion-independent scoring views.

Failure locus: pending.

### 2026-12-12: Teach reaction assignment on mixed offers

[Atom intervene](../experiments/2026-12-12_discovery_atom-intervene.md) learns which proposal to choose after the incumbent or a distractor disappears. The same measurement can supervise both a listed and a generated winner.

Failure locus: pending.

### 2026-12-12: Exact paid competition

[41700 and 41707](../experiments/2026-12-12_discovery_rival-mask.md) authenticated 25,342,995 physical positions across 16 views per FIT owner. 7,398/57,850 K15 withdrawn answers and 100/1,790 naturally absent answers return among two donors × four placements. The native H competitor often outranks a live listed answer. [41716](../experiments/2026-12-12_discovery_rival-mask.md) finds the best training-fold constant H penalty at 20% synthetic withdrawals recovers .38546 held RR vs raw .20837 and H-last .38459 with the right formula given.

Failure locus: objective. Fixed penalties all but disable H firsts on the 456 payable held withdrawals, from 147 raw to one. A raw score has different implications for a structure that maximized it among many generated variants and a database entry chosen by a different objective. Conditional learning remains a separate test.

### 2026-12-12: Factor the prior over the active source and within-source winner

[Conditional mixed offsets](../experiments/2026-12-12_discovery_mask-offset.md) asks whether both parent competition and agreement of independent edit paths can reveal when a winning alternative was not visible in the index. Cross-fit all learned terms on the actual training-view distribution and keep joint DB evidence.

Failure locus: pending.

### 2026-12-12: Complete three-boundary incidence on every blind offer

[Rival geometry](../experiments/2026-12-12_discovery_rival-three.md) gives the mixed listed and generated slate the same directed three-bond comparison as the original catalogue competition.

Failure locus: pending.

### 2026-12-12: Calibrated live offers

[Atom repriced](../experiments/2026-12-12_discovery_atom-repriced.md) trains the same two-cut model on conditional out-of-fold odds rather than common structure projection scores.

Failure locus: pending.

### 2026-12-12: Conditional mixed prior read

[41730 and 41733](../experiments/2026-12-12_discovery_mask-offset.md) improve RR .59954→.60694 and NLL 1.96538→1.86343 on 4,411 held payable examples vs a constant H penalty on top of joint DB scores. Source evidence accounts for .08668 of the .10195 NLL improvement, local site terms for the remainder.

Failure locus: training-signal. Twenty-three withdrawn firsts still leave 433 recoverable cases led by a rival. Successful deletions receive much higher weight in these training examples than natural absences. The learned odds measure the specified exposure law. Natural missingness remains unidentified.

### 2026-12-12: Evaluate with origin fixed

[Atom routing](../experiments/2026-12-12_discovery_atom-routing.md) compares using a reader to change slots between channels and choosing only within each set of alternatives.

Failure locus: pending.

### 2026-12-12: Signed native K3 parity

[41729, 41736 and 41744](../experiments/2026-12-12_discovery_rival-three.md) added directed products for 54,724 missing DB and 785,630 generated drawings across 16 FIT views, checked 880,966 products by independent physical deletion and recovered all signed path and mass bytes from the device.

Failure locus: none for measured geometry. Labels and transfer remain outside this test.

### 2026-12-12: Three-cut evidence and edited candidates

[Atom mixedtriad](../experiments/2026-12-12_discovery_atom-mixedtriad.md) combines conditional selection odds with all measured three-cut competition.

Failure locus: pending.

### 2026-12-12: [Atom intervene](../experiments/2026-12-12_discovery_atom-intervene.md)

41712/38 view-zero RR .29677→.64053 intact, .52603→.66086 recovered. 41737/41 W1 −.00561 and H1 −.01922.

Failure locus: training-signal. Recovery improves relative to the common native score but more than a third of intact cases select a generated winner. Role mixture differs across real slates.

### 2026-12-12: [Atom repriced](../experiments/2026-12-12_discovery_atom-repriced.md)

41740/56 .64441→.84147 intact, .27062→.44498 withdrawn. 41755/57 W1 −.00272, prospective +.00503, H1 −.00658, NP500 −.00705.

Failure locus: comparison. The price supplied to the training objective changes which problems the model solves. No consistent transfer to incumbent menus.

### 2026-12-12: [Atom routing](../experiments/2026-12-12_discovery_atom-routing.md)

41746/61 holding channel positions fixed recovers .00378 W1 [−.00038,.00835] on 41712, still −.00182 to anchor. 41740 residual −.00101 W1, −.00066 H1, −.00199 NP500.

Failure locus: comparison. Origin displacement explains part of the losses, but constrained reranking still fails to beat v13 for both mixed readers on all three exposed panels.

### 2026-12-12: [Atom mixedtriad](../experiments/2026-12-12_discovery_atom-mixedtriad.md)

41759/71/72/73 internal intact .84568 withdrawn recovered .46016. At .25 prospective +.00836 [+.00405,+.01300] W1 −.00608 [−.01268,−.00064] NP500 −.00827

Failure locus: comparison. Higher held RR on training menus and against the scalar on exposed history and prospective coexists with worse incumbent performance on W1 and NP500.
