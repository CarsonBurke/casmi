---
date: 2026-11-20
line: legacy
arm: replace-authentic-references-with-forward-predictions-on
status: legacy
result: f0-simulated vs measured references on 160 panels, RR@25 measured vs simulated: E180 .9017 vs .8735, public-within .9980 vs .9904, cross .9693 vs .8731; fwd-v2 .9619/.9971/.9260; little dual-unseen coverage
topics: forward-model, library-matching, formula-adduct
parent: Centred-f0 fixed lookup packages
moved_from: ABLATIONS.md line 15553 at b2b89c7b
---
### Replace authentic references with forward predictions on identical measured rivals (2026-11-20)

On 160 previously fixed two-energy panels, f0 replaced all reference spectra with predicted centroids conditioned on the query acquisition. Measured versus simulated RR@25 was .9017 vs .8735 on E180, .9980 vs .9904 within a public collection, and .9693 vs .8731 across collections. Each regime has 16 sampled targets, with near-rival prevalence restored to the original cohort. Formula-cluster intervals on the paired changes were [−.221,+.180], [−.023,−.001], [−.211,−.019]. A 50% reference-availability mask fixed by candidate key scored .9085/.9936/.9504. Within public collections, the small aggregate change concealed a rise from .014 to .465 in pair error on 14 near rivals. Across public collections, Tanimoto <.5 rivals accounted for −.0846 of the −.0962 change. Replaying 4,737 positive-training minibatches showed zero E180 near pairs where neither identity had been drawn, four such public-within pairs and two public-cross pairs. The all-simulated scores establish performance on these measured-candidate panels. They provide little coverage of the dual-unseen isomers that matter to de novo verification. All 3,006 condition-specific f0 templates rendered in a 34-second GPU lease. [Full arm, CE and band read](data/tmp/toys_20261119/astra/challenge_reference_fidelity/reader/RESULT.md) · [Exposure by metric identity and physical scan](data/tmp/toys_20261119/astra/challenge_reference_fidelity/reader/EXPOSURE.md)

On the same 160 panels, the fwd-v2 checkpoint at step 5,180 scored **.9619/.9971/.9260** when every candidate was conditioned on the query. Cross-collection RR was .8719 using the individual reference conditions. Its 14 public within-collection near-rival comparisons gave .042 pair error (measured .014, f0 .465). All 16 E180 pilot target identities were eligible for fwd-v2 training. The cold renderer took 92.8 s for the same 3,006 laws, above the 15–45 s prediction. Eight archive controls agreed at cosine ≥.999839. [Fwd-v2 renderer, provenance and comparison](data/tmp/toys_20261119/astra/challenge_reference_fidelity/fwdv2/RESULT.md)
