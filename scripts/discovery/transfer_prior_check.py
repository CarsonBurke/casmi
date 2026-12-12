"""After release, audit unresolved historical keys and the global exclusion policy."""

import json

import numpy as np

from casmi import usage
from scripts.discovery import refit_model_data as data
from scripts.discovery import rel_live_inputs, transfer_prior
from scripts.discovery import transfer_prior_history as history
from scripts.discovery import transfer_prior_lookup as lookup
from scripts.discovery.refit_model_data import require
from scripts.v33.masked_policy import population


def history_checks():
    public = transfer_prior.load("historical")
    live = rel_live_inputs.load(public.menu)
    order = live.selected()
    present = public.values.any(-1)
    keys = live.keys[order.clip(min=0)].astype("S14")
    require(not present[order < 0].any(), "padding with evidence")
    missing = np.unique(keys[~present & (order >= 0)])
    # A direct raw-key hit is only a reason to investigate a missing witness.
    # It does not attest the normalized key under the contest's metric.
    source = lookup.index(masked=True)
    bins, rows = history.matches(missing, source.keys)
    allowed = ~np.isin(rows, source.blocked)
    direct = np.unique(missing[bins[allowed]])
    ids, owner, tab = rel_live_inputs.source.offers()
    originals = population(rel_live_inputs.source.base.DATA).sort("uid")
    truth = originals["truth_key"].to_numpy().astype("S14")
    hidden = originals["masked_c3"].to_numpy()
    require(
        ids.equals(originals["uid"])
        and np.array_equal(owner, live.owner)
        and np.array_equal(tab["mk"].to_numpy(), live.keys),
        "changed acquisition order",
    )
    hit = (keys == truth[:, None]) & (order >= 0)
    blocked = np.isin(keys, truth[hidden]) & (order >= 0)
    require(
        hit.sum() == 792
        and (hit.sum(1) <= 1).all()
        and not present[blocked].any()
        and not np.isin(direct, truth[hidden]).any(),
        "altered support or masked key has public evidence",
    )
    summary = dict(
        receipt=public.sha256,
        program=data.digest(__file__),
        hidden_keys_any_position=int(blocked.sum()),
        unknown_distinct=len(missing),
        possible_raw_direct=len(direct),
        possible_exposures=int(np.isin(live.keys.astype("S14"), direct).sum()),
    )
    for name, cell in (("member", ~hidden), ("masked", hidden)):
        summary[name] = dict(
            n=int(cell.sum()),
            reached=int(hit[cell].sum()),
            known=int((hit & present)[cell].sum()),
            possible_raw_direct=int(np.isin(truth[cell], direct).sum()),
        )
    return summary


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = history_checks()
    result.update(usage=usage.process(), scope=scope.report())
    path = transfer_prior.ROOT / "historical_check.json"
    with path.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(data.digest(path), result)
