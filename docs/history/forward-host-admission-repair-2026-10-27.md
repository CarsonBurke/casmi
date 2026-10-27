# Forward neural qualification: host-admission repair

## Preserved failure

MLQ15153/attempt12082 failed exit1 after55.492s scheduler lease (54.6606s child,
52.6273s consumer). It remains unqualified under its original zero-graph-break gate.
All three arms ran after the exact layout control passed. Independent raw review found all15
saved warm/replay dictionaries (45 FP32 vectors) finite and byte-identical across arms:132real
and1788padding outputs, including LL, explained fraction and noise gate.

| Arm | Median GPU replay ms | Status |
|---|---:|---|
| Canonical strict scatter, base layout |1283.191406| Diagnostic only |
| Same scatter, extended layout |1285.586182| Exact layout control passed |
| General dense segments, extended layout |395.161896| Unqualified: route gate failed |

The apparent3.24725x speedup is not accepted neural qualification. Counters show three unique
Dynamo graphs and two actual GPU programs, within the frozen count ranges. The failure is five
graph breaks: three Boolean-returning warn-only policy queries and two native-BF16 capability
queries traced inside admission helpers. Candidate FX starts at a resumed forward after that
host eligibility call. No numerical drift or excessive specialization is needed to explain it.
Maximum observed ARM allocation was6,182,903,296bytes; startup-inclusive peak and final policy/
binding assertions were not durably recorded before failure. Do not replace those missing checks
with inference from output equality.

Source-bound originals remain in `data/tmp/forward_canonical_nn_qualification_20261027/`:
`terminal.json`, `compile-counters.json`, `arm-receipts.json`, `result-review.json`,
`scheduler-terminal.json` and separate `scheduler-charge-addendum.json`. Original15094 also
remains failed; v3 was not run in either study. Primitive15139 was already completed, not duplicated.

## Repair and new bounded qualification

Separate fresh host admission from private tensor computation. Public direct calls validate;
`compile_static` compiles only an explicitly opted-in tensor body and keeps host admission around
every invocation. Public `GraphedForward` replays also validate and reject a changed captured
backend/AMP policy. Direct calls require actual BF16 autocast; a replay checks the declared BF16
capture policy outside its internal autocast context. No compile-state skip or cached policy verdict.
The private body is an internal API, not a claimed security boundary. Generic models retain their
previous compilation route.

The new source fixture proves the tensor body AST unchanged against main ead7077 after removing
only the old host admission block. Learned state/schema, checkpoint, full input buffers, score law,
query/candidate identities and dense descriptor layout remain fixed. The reviewed v3 restoration
patch remains preserved and unapplied; it is a separate source change.

New packet: `data/tmp/forward_canonical_nn_qualification_repair_20261027/`.
Same all1920 primary outputs,132real, two warmups/three replays perarm, exact layout control
before candidate, nativeBF16 and noCPU/eager/precision substitute. Enforce `fullgraph=True`
upfront AND retain zero graph breaks plus2–3graphs/actualprograms. The manual replay runner
must invoke fresh host admission before every raw replay outside GPU-event timing.
Primary exception is persisted first; atomic incremental observations record completed checks and
pending work if later CUDA cleanup hangs. Missing observations remain missing.

Forecast before new outcomes:90% chance exact parity and zero graph breaks, conditional on this
boundary repair; replay speed point3.2x, practical gate2x. This uses the failed run's diagnostic
measurements and is not an independent quality prediction. Estimated40–100s total; one attempt,
180sMLQ cap including startup, SIGINT165/KILL170,22GiBfree admission. No full-panel, training,
sampling, held-job or scheduler changes. Root submits only after exact-source independent review.

One unisolated scalar CPU/Dynamo fixture unexpectedly initialized a CUDA context; its assertion
caught the resource-boundary incident. No CASMI forward was called. Internal compiler GPU work
and charge were not independently measured, so a GPU-free execution claim is not established.
The replacement uses a fresh GPU-hidden child before Torch import, a CUDA initialization trap and
custom scalar CPU graph backend. It does not authorize production-model CPU execution.

## Next science

A new fresh strict-v2/fresh-v3 selected-checkpoint contrast remains the next science candidate,
not an attention-causality or historical-cache comparison. Existing v3 step5772 needs the reviewed
26-tensor restoration; v2 step5180 is its fresh same-source baseline. Old nomination bars and
NP/PubChem/near-regression checks are preserved. Native v3 numerical admission and credible actual
packing/runtime bounds remain outstanding. Saved old receipts lack yielded batch counts; candidate
order changed and recursive collation prevents estimating from greedy count alone. A source-only
metadata/offset bound is under investigation; no new corpus scan is implied. Negative training
remains deferred rather than fitted to19selectedowners or six near pairs.

## Completed15166: preserved second evidence failure

Attempt12093 failed62.541s lease/61.369472s child. Zero graph breaks/three graphs establishes
the local host/core repair, and all45native vectors match, but the required executable evidence
remains incomplete: only candidate source retained; twoFXcache hits/one miss. Its own baseline
trace directory is empty and logs provide no exact cache-key/module link. No globalcache scan,
pickle load or earlier-baseline substitution was used. DiagnosticA/C4.023950x is unqualified.
Postfailure flags/input seals/state and memory were persisted; independent audit SHA75cabcbbe...
in the repair packet. Default scatter remainscontrol. The approved v3 source patch was applied
after process termination/sourceaudit release; actualMETA140/166statekeys verified, no v3native
measurement. Future cache-aware source capture must cover both load and compile hooks; another
GPUrun solely to regenerate missing source is not planned.
