---
idea: peak-graph-competition
title: Competition between intact peak explanations and local graph environments
status: building
since: 2026-12-12
pitch: learn the conditional information each measured peak contributes to each rival after comparing their mechanism-specific predictions
topics: inverse, architecture, neural-ranker
---

# Competition between intact peak explanations and local graph environments

## Claim

A spectrum can identify which bond neighborhood is present because only that local environment explains the *joint* changes across measured ions and acquisitions. Let a peak transformer see each candidate's marked fragmentation likelihood at every measured peak. Let the alternatives compete to explain each ion and communicate their residuals to the intact acquisition. Query the resulting evidence with local graph states, attending to peaks whose reliability changes when other peaks identify the mechanism. Optimize the complete posterior on real competing structures. The local graph states can explain unresolved chemistry even when no enumerated mechanism places an ion. The same conditional read can drive search toward missing structures by identifying atom environments that rival graphs cannot supply.

## Attempts

### 2026-12-12: Cross-attention on restored physical offers

[Peak and graph competition](../experiments/2026-12-12_discovery_peak-graph-competition.md) uses frozen marked path likelihoods, local environments and intact measured peak tuples.

Failure locus: pending

### 2026-12-12: Tie local states directly to their measured ions

[Directed competition](../experiments/2026-12-12_discovery_directed-peak-competition.md) removes the graph-only scoring path and uses states from the actual candidate-specific retained ends. Conserve formula evidence so every new correction must discriminate same-formula rivals.

Failure locus: pending

### 2026-12-12: Rapid overfitting when peak and root evidence remain separate

[40858/40901/40905](../experiments/2026-12-12_discovery_peak-graph-competition.md) changed retained Enveda-180 .907889→.911965, with .545742 vs .545285 historical .85/.15. Erasing path marks at fixed weights costs .00807/.00679 historical/prospective. Removing the pooled root dictionary gives .55026/.75879. The extra five passes after the selected second pass cut training NLL from .608 to .198 but cost .513 internal validation nats.

Failure locus: inputs. A separate set of summed per-peak signals and pooled candidate roots cannot show which directed environment supplied each measured ion. The assessment of graph-only memorization remains confounded with learning familiar local chemistry.

### 2026-12-12: Historical gains with limited directional attribution

[40977/41006/41009](../experiments/2026-12-12_discovery_directed-peak-competition.md) historical +.01258 [.00329,.02187], prospective +.00172 [−.00389,.00732]. Replacing the directional chemistry at every peak by its within-formula average at fixed quantized path counts changes these point gains by −.00292 and +.00118. 154/172 and 200/214 strict scalar errors have at least one occupied, equal-code observed product whose assigned chemistry differs from its strongest rival.

Failure locus: comparison. Fixed-weight erasures retain directional information inside physical mark rates and cannot prove which part of the improvement a separately trained multiplicity reader can recover.

### 2026-12-12: Train the matched support control

[Peak multiplicity](../experiments/2026-12-12_discovery_peak-multiplicity.md) asks whether a reader limited to measured peaks, assigned K1/K2 counts and frozen signals can retain transfer without extra chemistry.

Failure locus: pending

### 2026-12-12: Apply the same likelihood correction to generated keys

[Peak Duplex](../experiments/2026-12-12_discovery_peak-duplex.md) uses post-alias active draws, testing whether same-formula discrimination persists under fresh Duplex retrieval and generation.

Failure locus: pending

### 2026-12-12: Independent counts replicate part of the historical gain

[41028/44/45](../experiments/2026-12-12_discovery_peak-multiplicity.md) count-only vs directed −.00587 [−.01137,−.00038] historical and −.00090 [−.00508,+.00328] prospective. Remove directional assignment chemistry during learning as well as inference.

Failure locus: inputs. The calibrated mark shared by both models loses variation at matched path counts. Separately chosen early stops also changed the amount of training.

### 2026-12-12: Correction on the full alias-resolved menu

[41057/63](../experiments/2026-12-12_discovery_peak-duplex.md) directed peak correction brought Duplex external .608591→.614089 historical and .778364→.779380 prospective. Count-only .611269 and .782050. None of the paired simultaneous bands excludes zero.

Failure locus: unexplained. Candidate changes and the reranking prior both shift. The correction's modest effect on the refreshed catalogue alone indicates this cannot be attributed exclusively to generated keys.
