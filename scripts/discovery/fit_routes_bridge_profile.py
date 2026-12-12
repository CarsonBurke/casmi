"""Check held-out-free physical projection on FIT and a known native topology witness."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import usage
from scripts.discovery import fit_routes_bridge_graph as graph
from scripts.discovery import fit_routes_bridge_match as match
from scripts.discovery import (
    fit_routes_two_graph,
    ion_bridge,
    ion_bridge_issue,
    ion_bridge_release,
    rel_ions,
    rel_issue,
    rel_site_inputs,
)
from scripts.discovery import observed_bridge as bridge
from scripts.discovery import observed_bridge_channel as channel
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_fit_routes_bridge_20261212")


def source():
    sites = rel_site_inputs.load("fit")
    menu = rel_issue.load_fit()
    ions = rel_ions.load_fit()
    sid = np.unique(menu.sid)
    head = ion_bridge_issue._header("fit")
    require(
        menu.sha256 == sites.menu == head["menu"]
        and sites.sha256 == head["sites"]
        and ions.sha256 == head["ions"]
        and np.array_equal(menu.owners, ions.owners)
        and np.array_equal(sid[sites.index], menu.sid),
        "crossed FIT axes",
    )
    prior = ion_bridge_issue._open(
        ion_bridge.ROOT / "fit", ion_bridge_release.FIT, head, sid, sites.index, ions.values
    )
    return bridge.Inputs(
        sid,
        sites.unique,
        ions.values,
        prior.whole,
        prior.cut_off,
        prior.cuts,
        prior.mask,
        prior.index,
        prior.hit_off,
        prior.hits,
        role="fit",
        owners=ions.owners,
        sha256=prior.sha256,
    )


def profile():
    first = perf_counter()
    old = source()
    print("opened", perf_counter() - first, usage.process(), flush=True)
    witness = 19_548_573
    # Eight tiles around the certified false bridge. Read each physical tile once.
    ix = np.searchsorted(old.sid, witness)
    sid = np.unique(np.r_[old.sid[ix - 16384 : ix + 16384], np.int32(witness)])
    index = graph.addresses(old.sid, sid)
    stats = {}
    with TemporaryDirectory(dir=ROOT) as tmp:
        prefix = graph.masks(Path(tmp), sid, stats)
        print("source", stats, flush=True)
        counts = np.zeros(4, np.int64)
        t = perf_counter()
        for span, cols in graph.observed_sites.ordered(
            graph.ion_two_cut_build.ROOT, sid, graph.ion_two_cut_build.PIN
        ):
            _, part, sites, second, report = graph.native(cols, prefix, span)
            prior = index[span]
            live = np.flatnonzero(prior >= 0)
            known = prior[live]
            require(
                np.array_equal(part.whole[live], old.whole[known])
                and np.array_equal(sites[live], old.sites[known]),
                "changed composition or site support",
            )
            length = np.diff(part.cut_off)[live]
            require(np.array_equal(length, old.cut_off[known + 1] - old.cut_off[known]), "changed K1 counts")
            for i, slot in enumerate(live):
                a, b = part.cut_off[slot : slot + 2]
                c, d = old.cut_off[known[i] : known[i] + 2]
                require(
                    np.array_equal(part.cuts[a:b], old.cuts[c:d])
                    and np.array_equal(part.mask[a:b], old.mask[c:d]),
                    "changed cached K1 projection",
                )
            if len(report):
                require((sid[span][report[:, 0]] == witness).all(), "additional false bridges")
                feat = cols["bond_feat"].copy()
                feat[cols["bond_off"][report[:, 0]] + report[:, 1], 2] = 1
                cols = dict(cols, bond_feat=feat)
            dual = fit_routes_two_graph.native(cols, part.whole, part.cut_off)
            require(
                all(np.array_equal(a, b) for a, b in zip(second, dual, strict=True)), "changed K2 inventory"
            )
            counts += len(known), len(part.cuts), len(second[1]), len(report)
        print("native", counts.tolist(), perf_counter() - t, usage.process(), flush=True)
        require(counts[3] >= 1, "missing topology witness")
    old_slot = np.arange(len(old.sid), dtype=np.int32)
    for start in (0, 32_768):
        stop = start + 384
        t = perf_counter()
        changed = match.assign(old, old, old_slot, start, stop)
        elapsed = perf_counter() - t
        raw = replace(old, values=old.values[start:stop], index=old.index[start:stop])
        reference = channel.condition(raw)
        for name in ("values", "channel", "heavy", "hits", "hit_off", "isotope", "index"):
            require(np.array_equal(changed[name], getattr(reference, name)), "changed replay " + name)
        require(
            np.array_equal(changed["owner"], reference.owner + start)
            and np.array_equal(
                changed["position"], np.where(reference.position < 0, -1, reference.position + start * 128)
            ),
            "bad address",
        )
        print(
            "virtual",
            start,
            len(reference.owner),
            np.count_nonzero(reference.index),
            np.count_nonzero(changed["reuse"] >= 0),
            len(reference.hits),
            elapsed,
            flush=True,
        )


if __name__ == "__main__":
    with usage.Scope() as scope:
        profile()
    print(usage.process(), scope.report())
