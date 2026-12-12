"""Query-only reference retrieval, then aggregate coverage and frozen Direct pair decisions.

Uses only the public, visible competition inputs for spectrum-only descriptive statistics.
No competition predictions or inferred labels are produced.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
from numba import config, set_num_threads

from casmi.compile_cache import grant
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.retrieval import reflib_v2 as ref
from casmi.usage import process
from casmi.v32.input import load_test_bags
from casmi.v32.retrieval import bag_to_reflib_scans
from scripts.v33 import reference_ceiling_inventory as index
from scripts.v33 import reference_ceiling_transfer as model

VISIBLE = "2fa29c4aa06e93b48e0cd6619fd2de3f4e956f0019d242141678b7287f2b43e0"


def strata(scans):
    pmz = [s.precursor_mz for s in scans]
    acquisition = "single" if len(scans) == 1 else ("multi_pmz" if np.ptp(pmz) > 0.05 else "multi_same")
    polarity = sum(1 << int(i) for i in {s.is_neg for s in scans})
    return acquisition, polarity


def groups(raw, labels=None):
    keys = [strata(x) for x in raw]
    modes = np.array([x[1] for x in keys])
    acquisition = np.array([x[0] for x in keys])
    result = {"all": np.ones(len(keys), bool)}
    result.update({k: acquisition == k for k in np.unique(acquisition)})
    result.update(
        {
            k: modes == i
            for i, k in enumerate(("unused", "positive", "negative", "mixed"))
            if (modes == i).any()
        }
    )
    if labels is not None:
        result.update({k: labels == k for k in np.unique(labels)})
    return result


def observable(lib, q, hits):
    # Max entropy at the matching ion is an observation. It cannot establish
    # the identity of a new query or prove the presence of a catalogue answer.
    r = np.asarray([h["spec"] for h in hits], dtype=np.int64)
    observed = [h["sim"] for h in hits]
    window = r[index._window(lib, q, r)]
    top_frag = reliable = 0.0
    if len(window):
        a, b = np.where(
            (q.neg[:, None] == lib.is_neg[window])
            & (np.abs(q.pmz[:, None] - lib.precursor_mz[window]) <= q.pmz[:, None] * ref.TOL_PPM * 1e-6)
        )
        _, frag, count = lib._sims(q, a, window[b])
        top_frag = float(frag.max(initial=0))
        reliable = float(frag[count >= 4].max(initial=0))
    return dict(
        window=bool(len(window)),
        window_frag70=top_frag >= 0.70,
        window_frag90=top_frag >= 0.90,
        window_frag70_four=reliable >= 0.70,
        window_frag90_four=reliable >= 0.90,
        any70=max(observed, default=0) >= 0.70,
        any90=max(observed, default=0) >= 0.90,
        shifted70=any(h["sim"] >= 0.70 and h["spec"] not in window for h in hits),
    )


def issue(lib, scans, *, excluded=None):
    """No answer keys, training policy labels or offered candidate structures enter this step."""
    templates, metrics = [], []
    copies = 0
    digest = hashlib.sha256()
    for raw in scans:
        _, pool = ref.search_references(lib, raw, R=None, exclude=excluded)
        proposed = pool.select(8)
        hits = pool.select(8, filter_query_copies=True)
        copies += int([h["spec"] for h in proposed] != [h["spec"] for h in hits])
        if excluded is not None:
            require(not np.isin([h["spec"] for h in hits], excluded).any(), "blocked reference surfaced")
        # Optional reference metadata (neutral mass) may be absent. The
        # identity and score are the only fields entering either vote.
        payload = [{name: h[name] for name in ("spec", "mol", "sim")} for h in hits]
        digest.update(json.dumps(payload, sort_keys=True, allow_nan=False).encode())
        templates.append(payload)
        metrics.append(observable(lib, pool.query, hits))
    return templates, dict(
        counts=summary(metrics, groups(scans)), removed_queries=copies, digest=digest.hexdigest()
    )


def summary(records, masks):
    return {
        name: dict(
            n=int(mask.sum()),
            **{k: int(sum(q[k] for q, keep in zip(records, mask, strict=True) if keep)) for k in records[0]},
        )
        for name, mask in masks.items()
    }


def choices(starts, formula, score, keys):
    """One same-formula rival to the first answer, even when both would score zero."""
    out = []
    for lo, hi in zip(starts, np.r_[starts[1:], len(keys)], strict=True):
        order = lo + np.lexsort((keys[lo:hi], -score[lo:hi]))
        best = order[0]
        alt = order[(keys[order] != keys[best]) & (formula[order] == formula[best])]
        out.append((best, alt[0] if len(alt) else -1))
    return np.asarray(out, np.int64)


def bits_for(words, names):
    result = np.zeros((len(names), 32), dtype=np.uint64)
    for i, key in enumerate(names):
        if key in words:
            result[i] = np.frombuffer(words[key].to_bytes(256, "little"), dtype=np.uint64)
    return result


def scorecard(margins, correct, reversed_correct):
    """Positive evidence favours the original best. Ties keep its answer."""
    sign = np.asarray(margins)
    require(np.isfinite(sign).all() and not (correct & reversed_correct).any(), "invalid graded choice")
    eligible = correct | reversed_correct
    favor_a, favor_b = sign > 1e-10, sign < -1e-10
    decisive = (favor_a | favor_b) & eligible
    won = ((favor_a & correct) | (favor_b & reversed_correct)) & decisive
    return dict(
        n=len(sign),
        informative=int(eligible.sum()),
        baseline=int(correct.sum()),
        decisive=int(decisive.sum()),
        right=int(won.sum()),
        wins=int((favor_b & reversed_correct).sum()),
        losses=int((favor_b & correct).sum()),
        abstentions=int((eligible & ~decisive).sum()),
    )


def evaluate(inv, scans, templates, ids):
    from scripts.discovery.ion_transfer_policy import direct
    from scripts.discovery.member_structures_chem import load_drawings

    lib = inv.lib
    panel, rows, _, menu, score, _, _, _, _ = direct()
    order = np.argsort(panel["id"].to_numpy())
    require(panel["id"].to_numpy()[order].tolist() == ids, "arrival mismatch")
    idx = choices(menu.start, rows["formula"].to_numpy(), score, rows["mk"].to_numpy())[order]
    panel = panel[order]
    labels = panel["v13_cls"].to_numpy()
    smi = rows["smiles"].to_numpy()
    truth, names = panel["truth_key"].to_numpy(), panel["smiles"].to_numpy()
    own, labs = index.owner_rows(panel)
    candidate = np.where(idx >= 0, smi[idx], "")
    _, words = load_drawings(set(names) | set(candidate[idx >= 0]))
    bits = bits_for(words, candidate.ravel()).reshape(len(idx), 2, 32)
    keys = rows["mk"].to_numpy()[idx]
    modes = [strata(q)[1] for q in scans]
    complete = np.all(bits.any(axis=-1), axis=-1)
    eligible = (idx[:, 1] >= 0) & complete
    seq = np.flatnonzero(eligible)
    alternatives = np.repeat(keys[seq], 2, axis=0)
    nominated, _ = inv.nearest(bits[seq].reshape(-1, 32), np.repeat(np.asarray(modes)[seq], 2), alternatives)
    # Sole dependence of analogue inference on the baseline is the choice of which two to compare.
    votes = {name: np.zeros(len(idx)) for name in ("spectrum", "typed", "density", "support")}
    for j, i in enumerate(seq):
        pair = keys[i]
        votes["spectrum"][i] = model.query_vote(lib, templates[i], pair, bits[i])
        evidence = model.contrast(inv, scans[i], nominated[2 * j : 2 * j + 2], pair, bits[i])
        for name, value in evidence.items():
            votes[name][i] = value
    # Answers are consulted here for the availability ceiling and the external decision tally.
    oracle = bits_for(words, names)
    distinct, strengths = inv.nearest(oracle, modes, np.stack([truth, truth], axis=1), k=1)
    require((oracle.any(axis=1) == (distinct[:, 0] >= 0)).all(), "no eligible neighbours")
    available = []
    for i, hits in enumerate(templates):
        row = np.array([h["spec"] for h in hits], np.int64)
        mols = lib.spec_mol[row]
        target = truth[i].encode()
        direct_hit = lib.mol_metric_key[mols] == target
        cross = index.independent(lib, row, labs[i])
        require(labels[i] == "C1" or not direct_hit.any(), "unmasked C2/C3")
        require(not np.isin(lib.spec_orig_row[row], own[i]).any(), "own acquisition")
        analog = ~direct_hit & (lib.mol_ik14[mols] != target)
        tan = model.tanimoto(oracle[i : i + 1], inv.fp[mols])[0]
        best = float(tan[analog].max(initial=0))
        peak = strengths[i, 0]
        require(best <= peak + 1e-8, "template outside inventory")
        available.append(
            dict(
                fp=bool(oracle[i].any()),
                exact=bool(direct_hit.any()),
                independent_exact=bool((direct_hit & cross).any()),
                exact_first=bool(len(row) and direct_hit[0]),
                same_pol_50=peak >= 0.50,
                same_pol_70=peak >= 0.70,
                retrieved_50=best >= 0.50,
                retrieved_70=best >= 0.70,
                cross_50=bool((analog & cross & (tan >= 0.50)).any()),
                both=bool((best >= 0.50) and direct_hit.any()),
            )
        )
    masks = groups(scans, labels)
    correct = keys[:, 0] == truth
    reversed_correct = (keys[:, 1] == truth) & (idx[:, 1] >= 0)
    masks["either_supported"] = votes["support"] >= 0.5
    metrics = {
        name: {
            arm: scorecard(votes[arm][mask], correct[mask], reversed_correct[mask])
            for arm in ("typed", "spectrum", "density")
        }
        for name, mask in masks.items()
    }
    return dict(
        availability=summary(available, masks),
        decisions=metrics,
        with_rival=int((idx[:, 1] >= 0).sum()),
        with_bits=int(eligible.sum()),
    )


def main():
    set_num_threads(min(grant(), config.NUMBA_NUM_THREADS))
    lib = index.library()
    public = load_test_bags(checked(index.DATA / "raw/competition/test.parquet", VISIBLE))
    require(len(public) == 400, "public roster")
    _, visible = issue(lib, [bag_to_reflib_scans(b) for b in public])
    print("visible", visible, process(), flush=True)
    raw, blocked = index.inputs()
    scans = [bag_to_reflib_scans(b) for b in raw]
    hits, offline = issue(lib, scans, excluded=blocked)
    print("offline", offline, process(), flush=True)
    index.ROOT.mkdir(exist_ok=True)
    with (index.ROOT / "issued.json").open("w") as handle:
        json.dump(dict(visible=visible, offline=offline, offline_top8=hits), handle, allow_nan=False)
    allowed = np.ones(lib.n_spec, bool)
    allowed[blocked] = False
    inv = model.Inventory.make(lib, allowed)
    judged = evaluate(inv, scans, hits, [b.molecule_id for b in raw])
    summary = dict(visible=visible, offline=offline, judged=judged, usage=process(), allow_promotion=False)
    index.ROOT.mkdir(exist_ok=True)
    (index.ROOT / "coverage.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print("coverage", judged["availability"]["all"], judged["decisions"]["all"], process(), flush=True)


if __name__ == "__main__":
    main()
