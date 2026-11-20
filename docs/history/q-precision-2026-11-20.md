# Writer q precision and dependent artifacts

## Historical scoring arithmetic

- **A novel-z sampler.** The [run receipt](../../runs/aligned/ab/novel-z/holdout_reach/report.json)
  records BF16. At aligned `1275dbe85`, both the encoder and the
  CUDA-graphed incremental decoder run with device AMP. The head produces
  BF16 logits. `DecodeWorkspace._probabilities` calls `logits.float()`
  before the formula mask, FP32 log-softmax and temperature-one sampling.
  Chosen FP32 logp is added to the workspace's FP32 score. On the host,
  `aligned/reach.py::structures` converts these scores to Python floats,
  deduplicates literal trajectories at EOS and uses NumPy logaddexp
  reduction with float64 input to combine spellings of one canonical
  drawing. T-D uses the RNG-fixed runtime `d20266e` and the same probability
  dtypes. Its forced-prefix and suffix sums are FP32.
- **A D1 teacher.** `scripts/denovo/decoder_law.py::read` uses CUDA
  BF16 device AMP for both the encoder and the dense decoder. The decoder
  head emits BF16 logits. `token_nll` widens conditional and prior logits
  before masking and log-softmax. The chosen scores are then summed in
  FP32. D1 loads those totals into a Float64 NumPy buffer before
  `graph_log_mass` combines spellings. Native aligned `Writer.read` uses the unmasked
  `teacher_sums`, with `cross_entropy(logits.float(), ...)` and FP32
  sequence sums. An unmasked native q and the masked sample law are
  distinct even at the same precision.
- The historical discrepancy enters **before** those reductions. Both
  paths already widen their logits before taking probabilities. That
  cannot recover rounding from the output projection or earlier
  shape-dependent numerical error. D16's CPU intervention with BF16
  output-projection operands and FP32 output reduced one .486-nat gap to
  .025 nat, and another .135-nat gap to .106 nat. A wider output is
  therefore a candidate change, with residual drift to measure. The
  D17 common FP32 decoder reference took the latter path to .000019 nat.
  The historical A archive no longer has the token tapes needed to
  assign aggregate drawing-level differences to this effect.

## Consumer inventory

Store state is the observed local state on 2026-11-20. FP16 below refers
to serialized per-token terms, not neural arithmetic. The mainline
reader chooses BF16 on the local supported CUDA device.

| Artifact | Precision and binding | Downstream evidence exposed |
|---|---|---|
| Native c2 step-3000 release q, `data/eval_lists/v1/rows.parquet` | Compiled native `ScoreStep` with device BF16 AMP; `teacher_sums` with FP32 CE and sum | .510 q-driven placement or reorder, q_cond/q_prior controls, Astra and c2-rank's self-preference/placement analyses, native score controls for cross-writer and prospective policy reads |
| `data/aligned/c2tables/v1/eval` and `kgroups5k` | Published `read.json`. `TokenReader` runs BF16 network, computes per-token conditional/prior NLL in FP32 and exports FP16. `PairTable` reads the terms as FP32. Eval conditional score compared to release q gave p99 .00736 and max .02450, a like-for-like BF16 comparison | q, PMI, token heads, q-aware judges, judge head eval and fit, including physics/analog arms when they use c2 terms. The `writer_free` mode zeros the terms; c2 candidate roster dependence can still remain |
| `data/aligned/c2tables/v1/s2scan` and `t1` | Same planned BF16 `TokenReader` and FP16 export. No token arrays or read receipts were present at this audit | S2 physics base q/PMI and trained-head exports, T1 measured-pair q/PMI and head comparison once populated |
| `data/aligned/c2tables/v1/hn1` | Linked `tok.npy` and offsets from hardneg curriculum `v1/native/read`; BF16 CUDA producer, FP32 NLL and FP16 export | c2-rank `judge+hn`, `judge+hn-mined` and matched random control using native token features |
| A′ step-15000 `data/eval_lists/v1/q_aprime_step15000/scores.parquet` | `challenge_cross_q_score.py` explicitly BF16-autocasts encoding and `Writer.read`; the score is accumulated and transferred in FP32, then stored as Float64. 1,097,904 finite pairs | `challenge_cross_q_eval.py` origin and calibration comparisons, `challenge_safe_placement.py` alternate A′ issuer, comparisons of A′ with the released c2 judge |
| Hardneg c2 native signed features | CUDA `TokenReader` reads `judge/curriculum/v1/native`, `judge/respell/30d9112/pilot/native` and the registered guarded joint read; guarded main/blind are projections of that joint read. BF16 model, FP32 per-token NLL, FP16 stored. The 10-pair `judge/native/side` receipt explicitly says CPU. That tiny signed update consumes CPU features | Native token-judge training and any derived signed margin used for selection. The feature and feedback receipts bind exact immutable rows |
| Hardneg c5 signed measured mining `judge/measured/score_binding{,_next}.json` | Signed models are `c5-listwise`. `fit_cached.py` uses Float64 arithmetic on archived native `canon` and `prior` features, not a BF16 listwise fit. Their originating teacher reader follows the device-AMP scorer; the mining receipts do not independently record that run's device autocast dtype | Signed ranks, margins and any selections driven by their sign. Keep the qualifier on provenance. The actual c5 draw identities are physical observations |
| Macro D0 `c2side` and `c2side32` | An existing BF16/FP16-storage vs full FP32 paired read of 2,025 pairs. Raw scores change by median .14, p99 .99 nat; PMI by .18, p99 1.11. One cell flips; reported conclusions survive | Existing precision control for native scalar q/PMI. Its measured reference-fidelity assays do not establish stability of release-admission or hard-negative signs |

Other direct consumers of released `q_cond` are denovo's admission
contrast, rerank's reader, hierarchical fusion, provenance placebo and
q-selected f0-centre guide pool, plus Astra's f0 placement, q-origin
placebo and challenge writer analyses. A guide selected by q can depend
on BF16 even if its final evaluation reads only F. Independent F and
analog scalar scores do not become BF16 q merely by sharing that
roster.

The archive and deployed BF16 results describe the executions actually
scored. A different numerical law should use new artifacts and separate
paired calibration on the same physical candidate rows. For triage,
compare near-zero hard-negative margins and close raw q/PMI placement
decisions before replacing full tables. Evaluate native absolute score
drift separately from changes to within-query ordering. The writer-free
control metadata and the explicit FP32 D0 read survive as independent
references within their respective scope. No reread has been queued.
