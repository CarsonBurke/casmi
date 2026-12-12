---
date: 2026-12-11
line: discovery
arm: refit-shortcut
status: completed
result: "12,750 TRAIN same-formula owners. Retained precursor and acquisition counts alone permit at most .85893 RR@25 under fixed ordering, ≤.92947 even allowing target-relative ties, below .95938 observed. 15,107 of 18,038 owners share a formula with fitting keys."
topics: eval-protocol, shortcut-leakage, inverse, retrieval-recall
code: inline TRAIN census below
---

## 2026-12-11 · Before the count

Search for refit-model, refit-catalogue, acquisition-only, metadata-only, formula exposure and fit-key found the [known-answer score](2026-12-11_discovery_refit-model.md), [catalogue construction](2026-12-11_discovery_refit-catalogue.md), [signed measurement projection](2026-12-11_board_refit-spectra.md) and [structural vocabulary](2026-12-11_discovery_refit-structure.md). No acquisition-only ceiling on these 12,750 owners surfaced. The same-formula comparison had .95938 RR@25. This retrospective count uses approved TRAIN only. No score, weight, catalogue answer, selection or reserve reads and no refit.

Measure how often the 18,038 family-excluded owners share a formula with fitting positives. Count exact Morgan radius-two neighbors at .65 against same-formula fitting owners. A match of formulas creates an opportunity to face a previously fitted positive in the catalogue. Actual membership remains unknown. Expect more than half the owners to have such a formula. Compare this with the 823 owners facing close isomers inside the receiver. Predict fewer than one quarter of the 12,750 primary owners face a family mate in the receiver.

For the 12,750 primary owners, partition by formula and identical input signature. A fixed ranking can earn at most H(min(25,m)) total reciprocal-rank credit across m distinct targets sharing that signature, even granting an oracle the mapping from each signature to its target set. Compare support of precursor bins alone, acquisition tokens, both sets together and their actual BF16 weights. The latter includes the fragment-dependent global normalization. Predict a ceiling below .90 for the combined supports alone. This is an information bound for one deterministic order per signature, with random permutation over exact ties. It cannot establish which evidence a trained model uses.

Quantify how the forced change of answer in the registered cyclic control mechanically differs from random permutation. For a perfect matched predictor and uniformly chosen wrong target the expected RR@25 is (H(min(25,m)) − 1)/(m − 1) at width m. For any deterministic common order its expected wrong-target score rises by (1 − matched RR)/(m − 1). Report the minimum and the bound using the prior aggregate grade. The realized lexical cycle is one control and need not equal that expectation.

One CPU through cpujob with 2 GiB cap and 27s limit. Predicted 2–8 CPU-s (.0023 CPU-h), .8–1.35 GiB RSS, floor ~1 CPU-s and .65 GiB for the runtime, signed sparse and structure payloads and authentication. Use compact receiver-only signatures, indexed same-formula pairs and bounded bit operations. No GPU-s.

## 2026-12-11 · 37986 and a tighter test

37986 required 1.366 CPU-s, .768 GiB process RSS and .57 GB anon. In the 18,038-owner receiver, 15,107 share a formula with at least one fitting owner. There are 344,219 such cross-role pairs. Zero reach .65 Morgan radius-two Tanimoto. The median number of fitting owners per query formula was eight, p90 52, maximum 176. Among 12,750 primary cases, 12,205 overlap fitting formulas (334,524 pairs), median 16, p90 63, maximum 176. Exactly 1,778 primary owners have a family mate among their receiver rivals. A family exclusion removes the nearest fitted relatives. The [real catalogue](2026-12-11_discovery_refit-catalogue.md) can return training positives as rivals where the original receiver bank cannot. Actual catalogue membership of those fitting owners was not measured.

| Signature in addition to supplied formula | Owners uniquely identified within formula | RR@25 ceiling | First-place ceiling | Lexical rotation preserving signature |
|---|---:|---:|---:|---:|
| No other input | 0 | .46501 | | 12,750 |
| Precursor bin support | 38 | .46715 | .24306 | 12,673 |
| Adduct and energy bin support | 7,453 | .83678 | .73169 | 2,185 |
| Both supports | 7,473 | .83739 | .73271 | 2,171 |
| Both with globally normalized BF16 weights | 12,561 | .99626 | .99255 | 35 |

The forced wrong-target expectation under a uniform derangement is .32226 at perfect ordering. Given .95938 matched and allowing for printed precision, it can be no higher than .36288. The observed lexical cycle .33582 lies in that range. A forced cycle omits every original target. Its drop relative to the matched score combines real discrimination with this mechanical disadvantage and changes acquisition conditions as well as spectral peaks.

The weight comparison mixes scan counts and the full spectrum's norm. Search for acquisition signatures found no matching bound separating the two. Tighten the support ceiling using the exact retained counts before spectral normalization. Recover them from the common normalization factor and known scan count, requiring integer recovery and cross-checks in channels not truncated by the encoder. Conservatively grant any unresolved owner a unique signature. Predict the stronger ceiling remains below .93. One CPUjob with the same floor, cap and cost forecast as 37986, no raw metadata or scores.

## 2026-12-11 · Full acquisition count bound

37999 used 1.365 CPU-s, .758 GiB process RSS and .57 GB anon. Each of 12,750 measurable owners had fewer than 16 neutral-mass tokens. Their sum before normalization is exactly .32 times scan count up to floating-point precision. The integer multiplicity of every retained metadata token therefore follows by multiplying its measured value by that total, then dividing by the measured mass-token sum and its per-scan weight. Maximum rounding residual 4.94e−6 counts over bags of up to 107 scans. No unresolved owner. For 62 bags with 24 context tokens we require only that the per-channel total never exceeds scan count. Every other bag reproduced the entire scan count in each of the three context channels.

| Metadata counts in addition to formula | Owners sharing a signature with rivals | Fixed-order RR@25 ceiling | Fixed-order first ceiling | Rotation preserving signature |
|---|---:|---:|---:|---:|
| Absolute | 4,623 | .85893 | .76714 | 1,853 |
| Ratios reduced by common divisor | 4,646 | .85828 | .76604 | 1,867 |

Even the absolute counts fail to explain the .95938 joint result. The conclusion survives the grading convention. In any common score vector, order the m owners of one identical signature by their target scores. At position i, at least i−1 other targets beat or tie this one under any nonnegative tolerance. Its expected RR is at most .5 + .5/i for i≤25 because it can be first with probability at most 1/i. For larger i the uniform average over the first i positions, including all ranks beyond 25 as zero, is already below .5. Summed over groups, even favorable target-specific ties permit at most (.85893073 + 1)/2 = .92947. Among the 4,623 owners sharing signatures, ordinary common-order credit is at most .61094 and this tolerance-aware bound is .80547. The reported joint mean requires at least .88795 in this subset even granting perfect credit to every other owner. These bounds concern one common score vector per identical input. Numerical dependence on query order or independent candidate order would violate that assumption.

**Interpretation.** Some evidence beyond the explicit precursor and acquisition counts is necessary in the closed comparison. Both arms can exploit intensity distributions, peak resolution, library effects, replicate mixtures or real chemistry. This does not attribute the difference between them. The [encoder](../../scripts/discovery/refit_spectra_features.py) normalizes after pooling spectra and counting metadata. Keeping its two non-peak channels after normalization preserves peak-dependent scale through BF16 rounding. A true acquisition-only comparison needs independent normalization starting from counts. The leading LayerNorm in the [inverse](../../src/casmi/inverse/refit.py) attenuates pure changes of scale. A high signature ceiling on normalized weights is only a capacity bound.

The real catalogue question is substantially harder. [37965 and 37971](2026-12-11_discovery_refit-catalogue.md) measured 2,948 median candidates and 446 unavailable keys over the full receiver. All formulas were supplied and the training population is positive-only. The original and prospective catalogue assays can isolate ordering changes under that assumption. Neither observation tests blind precursor interpretation, retrieval outside the isomer store, written structures or transfer to a different acquisition mixture.

### Reproduction

Both jobs used `scripts/host/cpujob --mem 2G --threads 1 --time-limit 27s --name discovery-refit-shortcut -- env CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 .venv/bin/python -u -c '...'`. The two exact calculations below share their opening lines. Each prints only aggregates.

```python
import numpy as np
from casmi import usage
from scripts.discovery import panel_targets, refit_spectra, refit_structure
t = panel_targets.load()
s = refit_structure.load()
x = refit_spectra.load()
assert np.array_equal(t.owners, x.owners) and np.array_equal(t.owners, s.owners)
q = np.flatnonzero(t.fold == 0)
f = np.flatnonzero(t.fold != 0)
g = np.unique(s.formula, axis=0, return_inverse=True)[1].ravel()
width = np.bincount(g[q])[g[q]]
fit = np.bincount(g[f], minlength=g.max()+1)[g[q]]
use = width >= 2
assert len(q) == 18038 and use.sum() == 12750
def multiplicity(a):
    _, z, c = np.unique(a, axis=0, return_inverse=True, return_counts=True)
    return c[z.ravel()]
```

37986 continued with

```python
relative = multiplicity(np.column_stack((g[q], t.family[q]))) > 1
order = f[np.argsort(g[f])]
start = np.searchsorted(g[order], g[q])
count = np.bitwise_count(s.morgan).sum(1, dtype=np.int32)
close = np.zeros(len(q), bool)
owner = np.repeat(np.arange(len(q)), fit)
other = order[start[owner] + np.arange(len(owner)) - (fit.cumsum()-fit)[owner]]
for a in range(0,len(owner),4096):
    i, j = owner[a:a+4096], other[a:a+4096]
    h = np.bitwise_count(s.morgan[q[i]] & s.morgan[j]).sum(1, dtype=np.int32)
    close[i[100*h >= 65*(count[q[i]]+count[j]-h)]] = True
for name, keep in (("all",width>0),("primary",use)):
    print(name,int(keep.sum()),"same_fit",int((keep & (fit>0)).sum()),
          "fit_pairs",int(fit[keep].sum()),"fit_quantiles",np.quantile(fit[keep],[.5,.9,1]),
          "fit_close",int((keep & close).sum()),"same_receiver_family",int((keep & relative).sum()))
H = np.r_[0,np.cumsum(1/np.arange(1,26))]
def h(n): return H[np.minimum(n,25)]
n = width[use]
forced = np.mean((h(n)-1)/(n-1))
print("chance",np.mean(h(n)/n),"forced",forced,"upper",forced+1-.959375)
r = q[use]
signatures = np.zeros((len(r),80),np.uint32)
for i,j in enumerate(r):
    a,b = x.indptr[j:j+2]
    ids = x.indices[a:b]
    z = x.values[a:b].view(np.uint32)
    bf = (z+32767+((z>>16)&1))>>16
    for lo,hi,col in [(53248,61440,0),(65280,65536,16)]:
        left,right = np.searchsorted(ids,[lo,hi])
        stop = col + right-left
        assert stop <= (16 if col == 0 else 40)
        signatures[i,col:stop] = ids[left:right]
        signatures[i,col+40:stop+40] = bf[left:right]
idx = np.lexsort((t.keys[r],g[r]))
beg = np.flatnonzero(np.r_[True,np.diff(g[r][idx])!=0])
rot = np.roll(idx,-1)
rot[np.r_[beg[1:],len(idx)]-1] = idx[beg]
assert np.array_equal(g[r][idx],g[r][rot]) and np.all(idx!=rot)
for name, sl in (("mass",slice(16)),("context",slice(16,40)),("both",slice(40)),("weighted",slice(80))):
    sig = signatures[:,sl]
    same = multiplicity(np.column_stack((g[r],sig)))
    print(name,"unique",int((same==1).sum()),"max_rr",np.mean(h(same)/same),
          "max_first",np.mean(1/same),"cyclic_same",int(np.all(sig[idx]==sig[rot],axis=1).sum()))
print(usage.process())
```

37999 continued after the common opening lines with

```python
r = q[use]
H = np.r_[0,np.cumsum(1/np.arange(1,26))]
sig = np.zeros((len(r),81),np.uint32)
resid = 0
capped = 0
max_count = 0
for i,j in enumerate(r):
    n = int(x.owner_offsets[j+1]-x.owner_offsets[j])
    max_count = max(n,max_count)
    a,b = x.indptr[j:j+2]
    ids = x.indices[a:b]
    v = x.values[a:b]
    low,high,context = np.searchsorted(ids,[53248,61440,65280])
    if high-low >= 16:
        sig[i,80] = i+1
        continue
    assert high>low
    m = np.r_[ids[low:high],ids[context:]]
    w = np.r_[v[low:high],v[context:]].astype(float)
    group = np.searchsorted([65280,65312,65344],m,side="right")
    ratio = .32*n / w[group==0].sum()
    raw = w * ratio / np.array([.32,.12,.07,.08])[group]
    k = np.rint(raw).astype(np.uint32)
    resid = max(resid,np.max(np.abs(k-raw)))
    total = np.bincount(group,weights=k,minlength=4)
    assert np.all(k >= 1) and total[0] == n and np.all(total <= n)
    if (group>0).sum() == 24:
        capped += 1
    else:
        assert np.all(total == n)
    sig[i,:len(m)] = m
    sig[i,40:40+len(m)] = k
assert resid < .01
print("unresolved",np.count_nonzero(sig[:,80]),"caps",capped,"max_scan",max_count,"residual",resid)
idx = np.lexsort((t.keys[r],g[r]))
beg = np.flatnonzero(np.r_[True,np.diff(g[r][idx])!=0])
rot = np.roll(idx,-1)
rot[np.r_[beg[1:],len(idx)]-1] = idx[beg]
for mode in ("counts","relative"):
    if mode=="relative":
        gcd = np.maximum(1,np.gcd.reduce(sig[:,40:80],axis=1))
        sig[:,40:80] //= gcd[:,None]
    m = multiplicity(np.column_stack((g[r],sig)))
    multiple = np.sum(m>1)
    print(mode,"multiple",multiple,"max_rr",np.mean(H[np.minimum(25,m)]/m),
          "max_first",np.mean(1/m),"cyclic_same",int(np.all(sig[idx]==sig[rot],axis=1).sum()),
          "matched_RR_on_multiple_min",1-(1-.959375)*len(r)/multiple,
          "matched_first_on_multiple_min",1-(1-.926895)*len(r)/multiple)
print(usage.process())
```
