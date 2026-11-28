---
idea: discriminate-not-denoise
title: Discriminate, don't denoise
status: open
since: 2026-11-09
pitch: a loss made only of 'which of these isomers made this spectrum' spends every bit of gradient on the spectrum
topics: training-recipe, neural-ranker
---

# Discriminate, don't denoise

## Claim

**Discriminate, don't denoise**. A denoising loss spends most of its gradient on the structure prior: in `t1`
the denoising loss with the spectrum is .272 and without it .285, so about 5% of the gradient is about the
spectrum. A loss made only of "which of these isomers made this spectrum" spends every bit on the spectrum.

Source: [notepad](../history/ideas-notepad-2026-11-23.md); its checks and results moved below the claim.

## First test

- Fails if: judge rank after 20 minutes no better than `t1`'s chain rule.

## Attempts

### 2026-11-09: t1 denoiser's rank among 8 (notepad)

Rank among 8 went from .37 to .45 (chance .34) in 4 GPU-hours.

Failure locus: objective

### 2026-11-12: notepad status tag (migrated)

The notepad marked it `[building]`. No result was recorded.

Failure locus: pending

### 2026-11-10: t1 denoiser and the judge-only arm (notepad, migrated verbatim)

`t1` scored on the real shortlist ranks near chance (.02-.04 against the forward model's .26-.29): denoising is dead as a ranker, and rank among 8 mined rivals is not a metric to trust. The judge-only arm: .174 on the same rows after 19 GPU-minutes (swap control .029), still rising; fused it adds .09 to the forward score but .009 beyond forward + inverse, so it has to learn what the inverse model does not know. The judge was stopped while still rising, and fused
against an inverse that already carries most of its signal.

Failure locus: budget
