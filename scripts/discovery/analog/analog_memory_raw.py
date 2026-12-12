"""Transport the family-routed measured-memory channels to frozen, label-free raw menus."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from numba import njit, prange

from casmi import usage
from casmi.compile_cache import grant
from casmi.inverse import analog_memory as retrieval
from casmi.inverse import analog_memory_exact as entropy
from casmi.inverse import analog_memory_local as local
from casmi.inverse import analog_memory_support as drawing
from scripts.discovery import (
    analog_memory,
    analog_memory_donors,
    analog_memory_inputs,
    analog_memory_local,
    fit_projection,
    observed_bank,
    observed_bank_io,
    observed_bank_release,
    observed_bridge_issue,
    observed_bridge_release,
    observed_issue_release,
    observed_search,
    panel_targets_issue,
    rel_ions,
)
from scripts.discovery import (
    raw_references_library as lineage,
)
from scripts.discovery import (
    raw_references_match as acquisitions,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require
from scripts.v33 import masked_policy

ROOT = Path("data/tmp/discovery_analog_raw_20261212")
POLICY = "evidence"
NAMES = (*drawing.NAMES, *local.NAMES)
ROLES = ("prospective", "history")


def binding(role):
    require(role in ROLES, "unsupported raw evidence role")
    search, tape, menu = observed_issue_release.PINS[role]
    return dict(
        schema="casmi.discovery.analog-raw.v1",
        role=role,
        policy=POLICY,
        menu=menu,
        search=search,
        prices=tape,
        bank=observed_bank_release.SHA,
        ions=rel_ions.FIT,
        library=analog_memory_local.DONORS,
        bridge=observed_bridge_release.PINS[role],
        global_exclusion=lineage.REF_SHA if role == "history" else None,
        names=list(NAMES),
        controls=list(local.CONTROLS),
        promotion=False,
        producer=data.digest(__file__),
        code={
            m.__name__: data.digest(m.__file__)
            for m in (
                retrieval,
                retrieval.ref,
                entropy,
                local,
                drawing,
                lineage,
                acquisitions,
                masked_policy,
                observed_bank,
                observed_bank_io,
                observed_bridge_issue,
                observed_search,
                analog_memory_donors,
                analog_memory_inputs,
                analog_memory,
                panel_targets_issue,
                fit_projection,
            )
        },
    )


def historical(owners, ids):
    """Embargo entire FIT owners touched by the global mask or any alias."""
    blocked = lineage.historical_rows(ids)
    keys = ("spec_orig_row", "spec_mol", "mol_ik14", "mol_metric_key", "lib_names", "spec_lib")
    stage = lineage._arrays(lineage.REF, {k: lineage.STAGE[k] for k in keys})
    aliases = stage.mol_ik14, stage.mol_metric_key
    molecules = stage.spec_mol[blocked]
    deny = masked_policy.closure(
        set(stage.mol_ik14[molecules].tolist() + stage.mol_metric_key[molecules].tolist()) - {b""}, [aliases]
    )
    known = stage.lib_names[stage.spec_lib] != "clean_ext_v1"
    in_scope = np.zeros(len(stage.mol_ik14), bool)
    in_scope[masked_policy.matched_rows(aliases, deny)] = True
    masked = in_scope[stage.spec_mol]
    masked[blocked] = True
    excluded = stage.spec_orig_row[known & masked]
    pairs = fit_projection.fit_rows()
    rows = SimpleNamespace(owners=owners, pairs=pairs)
    _, metric = panel_targets_issue._source(rows)
    metric = metric.to_numpy().astype("S14")
    require(data.sha(metric) == fit_projection._binding()["keys"], "changed donor keys")
    blocked_owner = np.unique(pairs[np.isin(pairs[:, 0], excluded), 1])
    by_scan = np.isin(owners, blocked_owner)
    by_alias = np.isin(metric, np.array(sorted(deny), dtype="S14"))
    allowed = ~(by_scan | by_alias)
    require(
        allowed.any()
        and not np.isin(metric[allowed], list(deny)).any()
        and not np.isin(owners[allowed], blocked_owner).any(),
        "unmasked historical donor",
    )
    return allowed, dict(
        aliases=len(deny),
        by_scan=int(by_scan.sum()),
        by_key=int(by_alias.sum()),
        remaining=int(allowed.sum()),
    )


@njit(parallel=True, cache=True)
def _veto(rows, ids, starts, pmz, native, clean, r, full, trimmed, reference):
    """A mirrored scan disqualifies the complete donor before any drawing is read."""
    result = np.zeros(rows.shape, np.uint8)
    for i in prange(len(ids)):
        q = ids[i]
        for j in range(rows.shape[1]):
            d = rows[i, j]
            if d < 0:
                continue
            flag = 0
            for h in range(r[0][d], r[0][d + 1]):
                scan = r[3][h]
                a, b = r[4][scan], r[4][scan + 1]
                mz = r[5][a:b]
                intensity = r[6][a:b]
                for k in range(starts[q], starts[q + 1]):
                    delta = abs(pmz[k] - r[1][h])
                    u, v = native[0][k], native[0][k + 1]
                    w, z = clean[0][k], clean[0][k + 1]
                    flag |= acquisitions.processed(native[1][u:v], mz, native[2][u:v], intensity, delta)
                    flag |= acquisitions.processed(clean[1][w:z], mz, clean[2][w:z], intensity, delta)
                    if acquisitions._mirror(full, k, reference, h):
                        flag |= 4
                    if v - u != z - w and acquisitions._mirror(trimmed, k, reference, h):
                        flag |= 8
                    if flag:
                        break
                if flag:
                    break
            result[i, j] = flag
    return result


def screened(order, affinity, mask):
    denied = (mask > 0) | (order < 0)
    keep = np.argsort(denied, axis=1, kind="stable")
    return (
        np.take_along_axis(np.where(denied, -1, order), keep, axis=1),
        np.take_along_axis(np.where(denied, 0, affinity), keep, axis=1),
    )


def neighbors(role, search, library, ids):
    stats = {}
    begin = perf_counter()
    if role == "history":
        allowed, stats["historical"] = historical(library.owners, search.ids)
    else:
        require(role == "prospective", "unauthorized role")
        allowed = np.ones(len(library), bool)
    raw = acquisitions.acquisitions(role, search)
    q_raw = analog_memory_inputs.Raw(raw.starts, raw.pmz, raw.mode < 0, np.arange(len(raw.pmz)), *raw.native)
    d_raw = analog_memory_inputs.Raw.from_role("fit", library.owners)
    q = search.ions
    qp = retrieval.project(q.values)
    dp = retrieval.project(library.values)
    index = retrieval.make_index(dp, np.flatnonzero(allowed))
    candidates, affinity = retrieval.lookup(index, qp, ids)
    require(allowed[candidates[candidates >= 0]].all(), "disallowed coarse neighbor")
    del index
    found = perf_counter()
    # Reference tables keep the authorized physical scan axis after selection.
    active = np.zeros(len(library), bool)
    active[candidates[candidates >= 0]] = True
    selection = np.repeat(active, np.diff(d_raw.starts))
    reference = entropy.prepare(d_raw, selection)
    spans = np.arange(len(raw.pmz))
    full = acquisitions._prepare(spans, raw.native, raw.pmz)
    trimmed = acquisitions._prepare(spans, raw.clean, raw.pmz)
    mask = _veto(
        candidates,
        ids,
        raw.starts,
        raw.pmz,
        raw.native,
        raw.clean,
        retrieval._tuple(d_raw),
        full,
        trimmed,
        reference,
    )
    candidates, affinity = screened(candidates, affinity, mask)
    assigned = retrieval.select(ids, candidates, q.values, library.values, qp, dp, q_raw, d_raw, affinity)
    require(
        allowed[assigned.rows[assigned.rows >= 0]].all()
        and np.logical_or(
            (assigned.rows[:, :, None] == candidates[:, None, :]).any(-1), assigned.rows < 0
        ).all()
        and not (assigned.rows[search.observed[ids] == 0] >= 0).any(),
        "unapproved donor or unsupported query",
    )
    stats.update(
        scans=len(raw.pmz),
        unsupported=int(search.unsupported[ids].sum()),
        donors=int(active.sum()),
        candidates=int(np.count_nonzero(candidates >= 0)),
        blocked=int(np.count_nonzero(mask)),
        containing=int(np.count_nonzero(mask & 2)),
        equal=int(np.count_nonzero(mask & 1)),
        entropy=int(np.count_nonzero(mask & 12)),
        old_guard=int(assigned.copies.sum()),
        reached=int((assigned.rows[:, 0] >= 0).sum()),
        search_s=found - begin,
        copy_and_alignment_s=perf_counter() - found,
        owner_mask=data.sha(allowed),
    )
    print(role, "donor screen", stats, flush=True)
    return assigned, stats


def gather(bank, sid):
    """Use unique signed addresses in physical order, across only touched descriptor blocks."""
    unique, inv = np.unique(sid[sid >= 0], return_inverse=True)
    pos = np.searchsorted(bank.sid, unique)
    require((pos < len(bank.sid)).all() and np.array_equal(bank.sid[pos], unique), "drawing outside bank")
    matrix = np.empty((len(unique), drawing.WIDTH), np.uint8)
    back = np.full(sid.shape, -1, np.int32)
    back[sid >= 0] = inv
    bits = replace(bank.bits, row=bank.bits.row[pos], sequential=False)
    blocks = rows = transferred = 0
    if len(unique):
        for i, a, b, buf in observed_bank_io.blocks(bits, 0, len(unique), workers=grant()):
            observed_bank_io.transfer(bits, (i, a, b, buf), matrix[a:b], a, b)
            blocks += 1
            rows += b - a
            transferred += int(bits.index.off[i + 1] - bits.index.off[i])
    require(rows == len(unique), "missed physical rows")
    return matrix, back, dict(unique=len(unique), blocks=blocks, compressed=transferred)


def drawing_scores(bank, sid, assignments, stats):
    begin = perf_counter()
    matrix, back, stats["drawings"] = gather(bank, sid)
    middle = perf_counter()
    library, counts, _ = analog_memory.references()
    output = np.zeros((*sid.shape, len(drawing.NAMES)), np.float32)
    drawing.score_block(
        np.arange(len(sid)), back, matrix, library, counts, assignments.rows, assignments.features, output
    )
    stats.update(gather_s=middle - begin, drawing_s=perf_counter() - middle)
    return output


def project(role, profile):
    proof = binding(role)
    bank = observed_bank.open_bank(role, proof["search"])
    search = bank.search
    graph = observed_bridge_issue.load(role, policy=POLICY)
    require(
        graph.menu == proof["menu"]
        and graph.sha256 == proof["bridge"]
        and np.array_equal(graph.owners, bank.ids)
        and np.array_equal(graph.values, search.ions.values)
        and np.array_equal(search.banned, observed_search.exclusions(role)),
        "wrong raw menu or observations",
    )
    ids = (
        np.linspace(0, len(bank.ids) - 1, 128).round().astype(np.int64)
        if profile
        else np.arange(len(bank.ids))
    )
    sid = graph.sid[graph.index[ids]]
    require(not np.isin(sid, search.banned).any(), "removed physical drawing")
    library = rel_ions.load_fit()
    assigned, stats = neighbors(role, search, library, ids)
    begin = perf_counter()
    archive = analog_memory_donors.load(analog_memory_local.DONORS)
    require(np.array_equal(archive.owners, library.owners), "changed donor order")
    if profile:
        full = retrieval.Neighbors(
            np.full((len(search), retrieval.KEEP), -1, np.int32),
            None,
            np.zeros((len(search), retrieval.KEEP, retrieval.PEAKS), np.int8),
            None,
        )
        full.rows[ids] = assigned.rows
        full.assignments[ids] = assigned.assignments
    else:
        full = assigned
    rooted = local.measure(ids, graph, graph.sites, archive, library.values, full)
    stats.update(local_s=perf_counter() - begin)
    del archive, library
    whole = drawing_scores(bank, sid, assigned, stats)
    output = np.concatenate((whole, rooted), axis=-1)
    require(
        np.isfinite(output).all()
        and output.min() >= 0
        and output.max() <= 1.00001
        and not output[sid < 0].any()
        and not output[assigned.rows[:, 0] < 0].any(),
        "bad partial support",
    )
    stats.update(
        owners=len(ids),
        positions=int((sid >= 0).sum()),
        any_unique=int(np.count_nonzero(rooted[:, :, -1].max(1))),
        per_channel=np.count_nonzero(output, axis=(0, 1)).tolist(),
        sid=data.sha(sid),
    )
    print(role, "projection", stats, flush=True)
    return bank.ids, assigned, output, stats


def issue(role, profile, scope):
    spec = binding(role)
    owners, assigned, output, stats = project(role, profile)
    if profile:
        return
    target = ROOT / role
    ROOT.mkdir(parents=True, exist_ok=True)
    require(
        not target.exists() and not target.is_symlink() and binding(role) == spec,
        "stale or repeated raw release",
    )
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "release"
        stage.mkdir()
        np.savez(
            stage / "inputs.npz",
            owners=owners,
            values=output[:, :, : len(NAMES)],
            controls=output[:, :, len(NAMES) :],
            rows=assigned.rows,
            assignments=assigned.assignments,
            features=assigned.features,
        )
        receipt = dict(
            binding=spec,
            sha256=data.digest(stage / "inputs.npz"),
            stats=stats,
            scope=scope.report(),
            process=usage.process(),
        )
        (stage / "receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        stage.rename(target)
    print("Sealed", role, data.digest(target / "receipt.json"))


def load(role, *, controls=False):
    from scripts.discovery.analog_memory_raw_release import PINS

    spec = binding(role)
    root = ROOT / role
    require(
        root.resolve() == Path.cwd() / root
        and {p.name for p in root.iterdir()} == {"inputs.npz", "receipt.json"}
        and all(p.is_file() and not p.is_symlink() and p.stat().st_nlink == 1 for p in root.iterdir()),
        "untrusted raw channels",
    )
    raw = (root / "receipt.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == PINS[role], "different raw release")
    doc = json.loads(raw)
    require(doc["binding"] == spec, "role or issuer mismatch")
    with (root / "inputs.npz").open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == doc["sha256"], "changed raw payload")
        f.seek(0)
        with np.load(f, allow_pickle=False) as pack:
            owners = pack["owners"]
            values = pack["controls" if controls else "values"]
    names = local.CONTROLS if controls else NAMES
    require(
        values.shape == (len(owners), 128, len(names)) and values.dtype == np.float32,
        "invalid raw channel shape",
    )
    values.setflags(write=False)
    owners.setflags(write=False)
    return analog_memory.Channels(role, spec["menu"], owners, values, tuple(names), PINS[role])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=ROLES)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    with usage.Scope() as scope:
        issue(args.role, args.profile, scope)
    print(usage.process(), scope.report())
