"""Release measured reference edges on the issued raw owner and physical slot axes.

No candidate truth, assigned composition, labels, or prior rank is used to select
references. The frozen evidence prefix is joined for downstream auditing only.
"""

from __future__ import annotations

import argparse
import io
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numba import config, set_num_threads

from casmi import chem, usage
from casmi.compile_cache import grant
from casmi.data import corpus, mirrors
from casmi.inverse import analog_memory_exact
from casmi.isoformer import library_copy
from casmi.retrieval import reflib_v2
from scripts.discovery import observed_issue_rank as rank
from scripts.discovery import observed_issue_release as release
from scripts.discovery import observed_search
from scripts.discovery import raw_references_library as source
from scripts.discovery import raw_references_match as match
from scripts.discovery import refit_catalogue_build as catalogue
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.v33 import masked_policy

ROOT = Path("data/tmp/discovery_raw_references_20261212")
RAW_KEYS = "d9d07a5bb8f6f3d26c253647f7ab7405618e12509df278008e81fbf2d8568741"
ROLES = ("history", "test", "prospective")


def _binding():
    require(tuple(release.PINS) == ROLES, "incomplete physical releases")
    return dict(
        schema="casmi.raw.reference.v1",
        issuer=digest(__file__),
        releases={k: list(v) for k, v in release.PINS.items()},
        masked_library=source.REF_SHA,
        catalogue=observed_search.MASK_SHA,
        stage=source.STAGE,
        physical=source.PHYSICAL,
        dependencies={
            m.__name__: digest(m.__file__)
            for m in (
                source,
                match,
                rank,
                catalogue,
                masked_policy,
                mirrors,
                library_copy,
                reflib_v2,
                analog_memory_exact,
                corpus,
                chem,
                observed_search,
            )
        },
        allow_promotion=False,
    )


def diagnostic_order(x):
    """Strongest fragment match per identity. No prior, count bonus or menu cutoff."""
    valid = np.flatnonzero(x["matched"] >= 4)
    fields = (x["reference"], x["qscan"], x["key"], -x["full"], -x["fragment"], x["owner"])
    order = valid[np.lexsort(tuple(v[valid] for v in fields))]
    unit = np.rec.fromarrays([x["owner"][order], x["key"][order]], names="owner,key")
    return order[np.sort(np.unique(unit, return_index=True)[1])]


def candidates(lib, tables):
    """Cross-formula alias screen on donor identities, once across all three tapes."""
    s = lib.stage
    mol = np.unique(np.concatenate([s.spec_mol[t["reference"]] for t in tables.values()]))
    require(len(mol) > 0 and (s.mol_metric_key[mol] != b"").all(), "unkeyed donor")
    words = set(s.mol_metric_key[mol].tolist())
    skels = chem.skeletons([lib.smiles(k) for k in mol], workers=grant())
    wanted = np.unique(skels)
    source._bound(catalogue.ISO / "ik14.npy", RAW_KEYS)
    for name, pin in rank.KEY_TABLES.items():
        source._bound(catalogue.ISO / f"{name}.npy", pin)
    literal = masked_policy.hits(catalogue._read("ik14"), words)
    near = masked_policy.skeleton_candidates(catalogue._read("skel"), wanted)
    rows = np.union1d(literal, near)
    off, rep = map(catalogue._read, ("group_off", "group_rep"))
    group = np.searchsorted(off, rows, side="right") - 1
    visible = rows < off[group] + rep[group]
    rows, group = rows[visible], group[visible]
    # Rank issuance uses exactly the same canonical collision tables and persistent key cache.
    known, _, missing = catalogue._keys(rows)
    print("identities", len(mol), len(words), len(rows), "cold", missing, flush=True)
    if missing:
        cold = known == b""
        known[cold] = rank.witnesses(rows[cold])
    require((known != b"").all(), "uncertified representative")
    lookup = defaultdict(list)
    for sid, g, key in zip(rows, group, known, strict=True):
        if key in words:
            lookup[key].append((sid, g))
    return lookup


def bind(x, lookup, bank, layout, menu):
    """Join a donor key to all and only its admitted physical representatives."""
    require(np.array_equal(menu.ids, bank.ids) and menu.policy == "evidence", "mismatched shortlist")
    pairs = np.rec.fromarrays([x["owner"], x["key"]], names="owner,key")
    unique, inverse = np.unique(pairs, return_inverse=True)
    excluded = set(bank.search.banned.tolist())
    groups = bank.search.routes.group[layout.routes]
    sids, positions, offsets = [], [], [0]
    ranks = np.zeros(len(unique), np.int16)
    for i, (owner, key) in enumerate(unique):
        lo, hi = layout.route_off[owner : owner + 2]
        for sid, g in lookup.get(key, ()):
            if sid in excluded:
                continue
            at = lo + np.searchsorted(groups[lo:hi], g)
            if at >= hi or groups[at] != g:
                continue
            a, b = layout.starts[at], layout.ends[at]
            slot = a + np.searchsorted(bank.sid[a:b], sid)
            require(slot < b and bank.sid[slot] == sid, "admitted candidate missing")
            pos = layout.slot[at] + slot - a
            sids.append(sid)
            positions.append(pos)
            matched = np.flatnonzero(menu.sid[owner] == sid)
            if len(matched):
                require(len(matched) == 1 and ranks[i] == 0, "duplicate prefix identity")
                ranks[i] = 1 + matched[0]
        offsets.append(len(sids))
    return dict(
        **x,
        ids=bank.ids,
        link=inverse.astype(np.int32),
        prefix=ranks,
        off=np.asarray(offsets, np.int64),
        sid=np.asarray(sids, np.int32),
        position=np.asarray(positions, np.int64),
        order=diagnostic_order(x),
        external_order=diagnostic_order({**x, "matched": x["matched"] * x["external"]}),
    )


def measure(lib, profile):
    out, reports = {}, {}
    for role in ROLES:
        projection = observed_search.load(role, release.PINS[role][0])
        x, report = match.measure(lib, role, projection, profile=profile)
        out[role] = x
        reports[role] = report
        print(role, len(x["owner"]), len(np.unique(x["key"])), report, usage.process(), flush=True)
    return out, reports


def issue(profile):
    scope = usage.Scope()
    binding = _binding()
    lib = source.library()
    print("donors", lib.proof, usage.process(), flush=True)
    tables, reports = measure(lib, profile)
    lookup = candidates(lib, tables)
    print("catalogue", len(lookup), usage.process(), flush=True)
    if not profile:
        require(not ROOT.exists(), "refusing to overwrite the reference tape")
        with TemporaryDirectory(dir=ROOT.parent) as tmp:
            root = Path(tmp)
            for role in ROLES:
                bank, layout, _, menus = rank.open_all(role, *release.PINS[role])
                x = bind(tables[role], lookup, bank, layout, menus["evidence"])
                path = root / f"{role}.npz"
                np.savez(path, **x)
                reports[role].update(
                    sha256=digest(path),
                    owners=sha(x["ids"]),
                    nominated=len(x["off"]) - 1,
                    edges=len(x["sid"]),
                    pairs=len(x["owner"]),
                    connections=int(np.count_nonzero(np.diff(x["off"]))),
                )
                print(role, reports[role], usage.process(), flush=True)
                del bank, layout, menus, x, _
            require(_binding() == binding, "issuer changed during projection")
            doc = dict(binding=binding, roles=reports, library=lib.proof)
            (root / "receipt.json").write_text(
                json.dumps(doc, indent=2, sort_keys=True, allow_nan=False) + "\n"
            )
            root.rename(ROOT)
        print("pin", digest(ROOT / "receipt.json"))
    print(usage.process(), scope.report())


def load(role, pin):
    """Use link[t] to gather off[k]:off[k+1] positions for reference edge t."""
    require(role in ROLES and ROOT.resolve() == Path.cwd() / ROOT, "untrusted role")
    doc = json.loads(source._bound(ROOT / "receipt.json", pin).read_bytes())
    require(doc["binding"] == _binding() and set(doc["roles"]) == set(ROLES), "wrong reference policy")
    table = doc["roles"][role]
    path = source._bound(ROOT / f"{role}.npz", table["sha256"])
    with np.load(io.BytesIO(path.read_bytes()), allow_pickle=False) as f:
        x = dict(f)
    require(sha(x["ids"]) == table["owners"], "changed owner axis")
    for v in x.values():
        v.flags.writeable = False
    return x


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("profile", "issue"))
    args = parser.parse_args()
    set_num_threads(min(grant(), config.NUMBA_NUM_THREADS))
    issue(args.action == "profile")


if __name__ == "__main__":
    main()
