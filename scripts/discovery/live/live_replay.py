"""CPU verification of the single-query Direct search boundary on development inputs.

Run in its own process. Only the test harness handles historical query
coordinates. The live scorer receives original drawings, acquisition values,
per-peak Forward arrays and aggregate likelihoods. No ranks or labels.
"""

from __future__ import annotations

import gc
import json
import sys
from collections import Counter, defaultdict
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
import torch

from casmi.chem import morgan_cache, pack_morgan
from casmi.compile_cache import grant
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.physics.precursor_iso_ppm import measure_bag_precursor_isotopes
from casmi.retrieval.spec2fp_window import Spec2FPv4WindowScorer
from casmi.usage import process
from casmi.v32.input import bag_iso_scans, group_rows_to_bags
from casmi.v33.live_writer import _OPTIONAL, _RAW
from casmi.v33.observations import SERVE_SCORER
from scripts.discovery import live_evidence, live_inverse, live_search
from scripts.discovery.live_fingerprints import LiveFingerprints
from scripts.posterior import prepare as source
from scripts.v33.masked_policy import DATASET, opaque

LEGACY = Path(".worktrees/v6-makefast-p2/src/casmi")
TMP = Path("data/tmp")
RUN = TMP / source.RUN
E = RUN / "e_v32_zeroshot_aligned/e_ensemble.pt"
RAW_SHA = "5dc3249ff6d79ea3a84676e20cbc040b19e3ec06a0ed3c131ca6382b32d55d92"
PACK_SHA = "cd09d44df6e8e94adbbf82086193f6ab5e4012b745ca20b6f9f6685f21ecca3a"
FWD_SHA = "1c7360eca1a6c0db0ae500b242fa8564628a556a504a33f6b132afccadbb6ecd"
PEAK_SHA = "b97f0741df7993bdcb435537a463a2c8fc1c993e1344531c8bb67cffe7fc1a9c"
C1_SHA = "d90fead0aa284720da4ca8be635f13d980f84a6e739d7a51153e61765166770d"
FP_SHA = "22b3c30c7bb16f8bbc58ead1a3e5c461735280a1ed337bffad882edd85538ae8"
ENC_SHA = "b7969264d3e8433f834f6d525c844caa2731e53e26282e4b76d20b97510042ec"
FIELDS = [
    "peak_mz",
    "peak_feat",
    "peak_adduct",
    "peak_w_safe",
    "peak_ll",
    "peak_explained",
    "peak_llr",
    "peak_matched",
    "cand_valid",
    "formula_id",
    "ll_fwd",
    "fwd_ll_obs",
    "fwd_unmatched_mass",
    "fwd_smooth_log_m",
]
CAND = [
    "metric_key",
    "smiles",
    "formula",
    "exact_mass",
    "precursor_hyp_type",
    "is_alt_precursor_hyp",
    "hyp_adduct",
    "hyp_neutral_mass",
    "is_c3",
    "in_analog_delta_m",
    "in_brics",
    "in_move_regio",
    "in_beam2step",
    "in_isorefine",
    "in_guided",
    "c3_seed_sim",
    "c3_op_prior",
    "c3_n_support",
    "c3_brics_core_retention",
    "s_ret",
    "in_coconut_or_lotus",
    "n_curated_dbs",
    "pc_lit",
    "synonyms",
    "n_cids",
    "s_c1",
    "c1_sim_max",
    "c1_frag_max",
    "c1_n_matched_peaks",
    "c1_log_lr",
    "in_coconut",
    "in_lotus",
    "organism_count",
    "patents",
]


def _source(name, sha, alias=None):
    path = checked(LEGACY / (name.replace(".", "/") + ".py"), sha)
    spec = spec_from_file_location(alias or "casmi." + name, path)
    mod = module_from_spec(spec)
    require(spec.name not in sys.modules, "preloaded producer")
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _models():
    _source("retrieval.compact_c1", C1_SHA)
    factor = _source("bayesian.v31_factorised_serve", live_search.FACTORISED)
    _source("v32.pipeline", live_search.PIPELINE)
    archive = _source("forward.peak_comparative", PEAK_SHA, "_native_peak_oracle")
    path = RUN / "part5_v32_zeroshot_dropalt_export/v32_factorised_params_f010.json"
    aligned, params = live_evidence.load_aligned_pair(evidence_path=E, prior_path=path)
    data = torch.load(E, map_location="cpu", weights_only=True)
    cfg = archive.PeakComparativeConfig(**data["cfg"])
    model = archive.PeakComparativeResidual(cfg)
    (state,) = data["state_dicts"]
    model.load_state_dict(state, strict=True)
    old = factor.UnifiedEvidenceEnsemble([model], cfg, device=torch.device("cpu"), metadata=data["metadata"])
    scorer = Spec2FPv4WindowScorer.from_checkpoint(
        checked(DATASET / "spec2fp_v4_final.pt", SERVE_SCORER), device="cpu"
    )
    return aligned, old, params, scorer


def _select(ids):
    archive = RUN / f"e_pack_{source.TEST}_p256_chunks/chunk_000.pt"
    records = []
    # Only these fields may survive the historical training-format archive.
    for item in torch.load(checked(archive, PACK_SHA), weights_only=False, map_location="cpu"):
        uid = item["query_id"]
        if opaque(uid) in ids:
            packed = {k: item[k] for k in FIELDS}
            records.append((uid, item["metric_keys"], packed, item["cand_phys_feat"]))
            if len(records) == 16:
                break
    require(len(records) == len({r[0] for r in records}) == 16, "wrong replay sample")
    return records


def _read(path, cols):
    return pl.read_parquet(checked(TMP / path, source.INPUTS[path]), columns=cols)


def _coordinates(ids, selected):
    keys = _read(source.CANON, ["uid", "smiles", "mk", "metric_key", "is_alt_precursor_hyp"])
    keep = [u for u in keys["uid"].unique() if opaque(u) in ids]
    require(len(keep) == len(ids) == 845, "changed eligible projection")
    rows = keys.filter(pl.col("uid").is_in(keep))
    primary = rows.filter(is_alt_precursor_hyp=0)
    multiples = primary.group_by("uid", "mk").len().filter(pl.col("len") > 1)
    print(
        "census",
        dict(
            rows=len(rows),
            primary=len(primary),
            canonical_changed=sum(primary["metric_key"] != primary["mk"]),
            collisions=len(multiples),
            impacted=multiples["uid"].n_unique(),
            duplicate_rows=int((multiples["len"] - 1).sum()),
        ),
        flush=True,
    )
    lookup = rows.filter(pl.col("uid").is_in(selected)).select("smiles", "mk").unique()
    require(lookup["smiles"].n_unique() == len(lookup), "ambiguous drawing key")
    return dict(lookup.iter_rows())


def _fingerprints(wanted):
    path = RUN / f"fp_cache_{source.TEST}.npz"
    with np.load(checked(path, FP_SHA), allow_pickle=True) as z:
        found = {s: i for i, s in enumerate(z["smiles"]) if s in wanted}
        packed = z["fp_u8"][list(found.values())]
        values = {s: f.tobytes() for s, f in zip(found, packed, strict=True)}
    n = len(values)
    cache = morgan_cache()
    cached = cache.found(pl.Series("smiles", sorted(wanted.difference(values)), dtype=pl.String))
    idx, _, off = cache.arrays()
    bits = pack_morgan(idx, off, cached["row"].to_numpy())
    values.update((s, f.tobytes()) for s, f in zip(cached["smiles"], bits, strict=True))
    missing = sorted(wanted.difference(values))
    print("fingerprints", dict(archive=n, sparse=len(cached), missing=len(missing)), flush=True)
    if missing:
        with TemporaryDirectory(dir=TMP, prefix="live_replay_") as d, LiveFingerprints(Path(d)) as fp:
            values.update(fp.for_candidates([dict(smiles=s) for s in missing], retriever=None))
    require(set(values) == wanted and all(any(x) for x in values.values()), "empty fingerprint")
    return values


def _tables(uids):
    raw = _read(
        f"{source.SPLIT}/{source.TEST}/assembled_candidates.parquet",
        ["query_id", "mol_id", *CAND, "log_p_iso", "log_p_ppm"],
    )
    raw = raw.filter(pl.col("query_id").is_in(uids))
    fwd = pl.read_parquet(checked(RUN / f"fwd_v8_3dom_{source.TEST}.parquet", FWD_SHA))
    fwd = fwd.filter(pl.col("mol_id").is_in(raw["mol_id"].unique().implode()))
    ref = _read(f"{source.SCORE}/oof_{source.TEST}.parquet", ["query_id", "metric_key", "log_L_E"])
    ref = ref.filter(pl.col("query_id").is_in(uids))
    require(len(raw) == len(ref), "incomplete score reference")
    return raw, fwd, ref


def _rank(hits):
    scores = {}
    for h in hits:
        scores[h.key] = max(scores.get(h.key, -np.inf), h.score)
    return sorted(scores, key=lambda k: (-scores[k], k))[:25]


def _hit_rows(hits, keys):
    """Bind by raw metric key in the frame's current physical order."""
    row = {key: i for i, key in enumerate(keys)}
    require(len(row) == len(keys), "ambiguous physics row")
    return np.array([row[h.metric_key] for h in hits], dtype=int)


class _Trace:
    def __init__(self, model):
        self.model, self.cfg = model, model.cfg

    def score_bag(self, x, **kw):
        self.features = x["cand_phys_feat"]
        self.formula = x["formula_id"]
        self.scores, delta = self.model.score_bag(x, **kw)
        return self.scores, delta


def _test(qid, keys, packed, features, *, tables, draws, fps, raw, enc, models, counter, errors):
    aligned, oracle, params, scorer = models
    rows, fwd, ref = tables
    df = rows.filter(query_id=qid)
    indices = {s: i for i, s in enumerate(df["metric_key"])}
    require(len(df) == len(indices) == len(keys) == len(set(keys)), "changed candidate support")
    df = df[[indices[k] for k in keys]]
    mid = int(df["mol_id"][0])
    forward = fwd.filter(mol_id=mid).unique("metric_key", keep="first", maintain_order=True)
    forward = df.select("metric_key").join(
        forward, on="metric_key", how="left", validate="1:1", maintain_order="left"
    )
    reference = dict(ref.filter(query_id=qid).select("metric_key", "log_L_E").iter_rows())
    target = np.array([reference[k] for k in keys])
    x = dict(packed, cand_phys_feat=features)
    y, _ = oracle.score_bag(x)
    errors["historical_cpu_vs_oof_e"].append(y - target)
    counter["candidates"] += len(y)
    counter["invalid_candidates"] += int((~packed["cand_valid"]).sum())
    counter["clipped_low"] += int((features[:, 8] < -5).sum())
    counter["missing_retrieval"] += int((features[:, 8] == 0).sum())

    observations = raw.filter(molecule_id=opaque(qid)).iter_rows(named=True)
    (bag,) = group_rows_to_bags(live_inverse._anonymous(observations))
    z = scorer.encode_single_bag(bag)
    i = enc["ids"][mid]
    for field in ("z_spec", "z_rank"):
        errors[field].append(getattr(z, field) - enc[field][i])
    bits = np.frombuffer(b"".join(fps[s] for s in df["smiles"]), dtype=np.uint8).reshape(len(df), 256).copy()
    fresh = scorer.score_fp_u8(z, bits)
    active = features[:, 8] != 0
    errors["fresh_s_ret"].append(fresh[active] - features[active, 8])
    cands = df.select(CAND).to_dicts()
    assembled = dict(
        cands=cands,
        spec2fp_enc=z,
        iso_obs=measure_bag_precursor_isotopes(bag_iso_scans(bag)),
    )
    args = dict(
        assembled=assembled,
        packed_per_peak=packed,
        mk_fn=draws.__getitem__,
        ll_fwd=forward["ll_fwd_sum"].to_numpy(),
        ll_agg={k: forward[k].to_numpy() for k in ("ll_fwd_max", "ll_fwd_mh_mean", "ll_fwd_nonmh_mean")},
        v32_params=params,
    )

    def issue(net):
        return live_search.V32Search(lambda *a: (dict(args, evidence_ensemble=net), fps))(bag, scorer, z)

    trace = _Trace(aligned)
    try:
        hits = issue(trace)
    except ValueError as exc:
        counter[f"rejected {exc}"] += 1
        errors["corrected_vs_native"].append(aligned.score_bag(x)[0] - y)
        errors["unshifted_vs_native"].append(aligned._ensemble.score_bag(x)[0] - y)
        return
    plain = _Trace(aligned._ensemble)
    old_hits = issue(plain)
    counter["issued"] += 1
    counter["primary"] += len(hits)
    counter["formula_differences"] += int(np.count_nonzero(trace.formula != packed["formula_id"]))
    counter["active_feature_differences"] += int(np.count_nonzero(trace.features[:, 8:] != features[:, 8:]))
    errors["live_vs_archived_native"].append(trace.scores - y)
    errors["live_vs_oof_e"].append(trace.scores - target)
    errors["live_shift_effect"].append(trace.scores - plain.scores)
    if np.array_equal(trace.formula, packed["formula_id"]) and np.array_equal(
        trace.features[:, 8:], features[:, 8:]
    ):
        shifted, previous = trace.scores, plain.scores
    else:
        shifted, _ = aligned.score_bag(x)
        previous, _ = aligned._ensemble.score_bag(x)
    errors["corrected_vs_native"].append(shifted - y)
    errors["unshifted_vs_native"].append(previous - y)
    ii = _hit_rows(hits, df["metric_key"])
    for field in ("log_p_iso", "log_p_ppm"):
        errors[field].append(np.array([getattr(h, field) for h in hits]) - df[field].to_numpy()[ii])
    original, changed = _rank(old_hits), _rank(hits)
    counter["top1_flips"] += int(original[0] != changed[0])
    counter["top25_unchanged"] += int(original == changed)
    counter["top25_retained"] += len(set(original) & set(changed))
    counter["top25_slots"] += len(changed)


def main():
    torch.set_num_threads(min(grant(), 4))
    raw = pl.read_parquet(
        checked(TMP / "v33_masked_20261211/inputs/test.parquet", RAW_SHA), columns=sorted(_RAW | _OPTIONAL)
    )
    ids = set(raw["molecule_id"])
    selected = _select(ids)
    gc.collect()
    uids = [r[0] for r in selected]
    draws = _coordinates(ids, uids)
    tables = _tables(uids)
    fps = _fingerprints(set(draws))
    cache = TMP / "v32_full_slates_20261211/spec2fp_query_cache_1012q.npz"
    with np.load(checked(cache, ENC_SHA), allow_pickle=False) as a:
        enc = dict(
            z_spec=a["z_spec"], z_rank=a["z_rank"], ids={int(v): i for i, v in enumerate(a["mol_ids"])}
        )
    models = _models()
    print("prepared", process(), flush=True)
    errors, counter = defaultdict(list), Counter()
    with torch.inference_mode(), live_evidence.GroupedCPUAttention():
        for n, record in enumerate(selected, 1):
            _test(
                *record,
                tables=tables,
                draws=draws,
                fps=fps,
                raw=raw,
                enc=enc,
                models=models,
                counter=counter,
                errors=errors,
            )
            if n == 1 or n % 4 == 0:
                print(n, dict(counter), process(), flush=True)
    for key, chunks in errors.items():
        a = np.abs(np.concatenate(chunks))
        print(
            key,
            json.dumps(
                dict(
                    n=len(a), nz=int(np.count_nonzero(a)), p50_p99_max=np.quantile(a, [0.5, 0.99, 1]).tolist()
                )
            ),
        )
    require(max(float(abs(a).max()) for a in errors["corrected_vs_native"]) == 0, "archive mismatch")
    require(counter["issued"] == len(selected), "not all queries reached the scorer")


if __name__ == "__main__":
    main()
