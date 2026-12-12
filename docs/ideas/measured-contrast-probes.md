---
idea: measured-contrast-probes
title: Choose extra measured ions that separate plausible structures under a matched null
status: open
since: 2026-12-12
pitch: Spend each measurement slot on distinctions among plausible structures and keep the choice invariant to swapping an observation and its matched control.
---

# Choose extra measured ions that separate plausible structures under a matched null

## Claim

Every measurement is a question for a particular set of competing structures. An intense peak predicted by every plausible alternative may be less informative than a weak one predicted by only one. Let the joint reader compress its entire observation stream by the expected distinctions it can make among still-confusable structures. Use the current candidate probabilities and physical witness assignments to select additional measurements. Preserve a representation of the differences that matter for decisions and carry the remaining unsupported evidence as exposure. Run the same operation during training and serving.

Selection can manufacture signal by rewarding a hypothesis with many opportunities to match a noisy peak. Give every proposed measurement a paired shadow with the same acquisition, intensity, carrier and local opportunity. Choose the pair by their joint ability to distinguish, without revealing which endpoint is real. Compare their responses in the reader. Under conditional exchangeability of the two endpoints this preserves zero expected signed null response after adaptive selection. Check exchangeability separately on physically plausible controls with the same masks and candidate sets. Reuse measurements sharing one acquisition cause as a joint contrast.

## Attempts

### 2026-12-12: Weighted ambiguity and symmetric probes

[39865 on the visible 400](../experiments/2026-12-12_discovery_prospective-contrast.md) found 35.23% of the post-path same-formula pair mass tied by the binary 96 signatures despite only 0.94% pair incidence. Full omitted measurements split 38.78% of that mass. Sixteen paired probes recover 95.34% of those distinctions. Matched-control excess +.263 per mark under one-sided selection falls to −.0055 with symmetric selection.

Failure locus: inputs. Broad 20 mDa incidence can include both nearby controls. The original-minus-shift contrast under symmetric selection at 16 was −.00008 ± .00479 owner SE. A split of binary signatures does not establish the correct choice. Test precise mass and matched opportunities on those same candidate sets. No outcomes, training or deployment changes in this attempt.

### 2026-12-12: Mass precision and measured opportunity density

[39925 on the same visible 400](../experiments/2026-12-12_discovery_prospective-precision.md) shows a +.07779 ± .00697 excess of weighted within-formula disagreement per 16 selected probe slots at 5 ppm after matching broad opportunity counts, with a control–control difference −.00041 ± .00453. Omitted measurements split 27/101 top-two ties vs 20 and 23 by the two shifted controls. Both paired selections retained all 27.

Failure locus: comparison. No labels here. Original responses may distinguish more alternatives yet favor a wrong candidate. Measure incremental direction with the same selector on already released development acquisitions.

### 2026-12-12: Conditional gain on the two development rosters

[40072/73](../experiments/2026-12-12_discovery_prospective-probes.md) froze symmetric 16-probe support differences under 5 ppm measured and two mass controls. Corrected raw RR changed by +.00073 prospective, −.00077 historical, with simultaneous family intervals spanning zero. Favorable:adverse movements against the strongest same-formula rival were 523:328 and 152:111 but 73:71 and 22:21 against a rival with the same original 96 signatures.

Failure locus: objective. The binary intervention ignores which pathways should fire, at what intensity and in which chemical environments. At this prescribed price it worsens conditional negative log likelihood and the favorable marginal directions disproportionately reinforce previous wins. No support for deploying this fixed additive intervention. Sufficient distinguishing information and a well-calibrated response remain separate questions.

### 2026-12-12: Exact chemical comparison and scalar ceilings

[40207 and 40216](../experiments/2026-12-12_discovery_prospective-cap.md) found that on errors against the actual same-formula winner, 130/171 history and 212/265 prospective already have different binary K1/K2 support at 96. Product and residual sets using all measurements raise those counts to 152 and 236. Multiplicity raises them to 164 and 253. An oracle choosing the paired score weight independently for each owner can make only 13 and 52 first at positive weight.

Failure locus: objective. A single positive scaled difference between the real and matched control support is insensitive to which products should be emitted. Product composition and residual sets preserve the same exact aliases here. Many further distinctions reside in multiplicities, yet their appropriate sign is still unknown. Compare path activity and competitive chemical preference on the acquired alternatives.
