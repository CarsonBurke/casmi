"""Keep inference and gate effects separate on arbitrary sparse structure pools."""

import numpy as np

from scripts.discovery import observed_issue_rank as rank

ARMS = ("late", "public", "graph", "full")
FIELDS = dict(
    sid=np.int32, positions=np.int64, groups=np.int32, scores=np.float64, gate=np.float64, native=np.float32
)


def prices(native, graph, public, coeff, lengths, log_mass, *, arms=ARMS, adjustment=None):
    """One owner. Return (selection priority, final logit) for each gate.

    The same evidence recipe determines all final logits. A supplied formula
    adjustment acts on the full model before selection and after selection.
    """
    if not (
        native.shape == graph.shape == public.shape == (lengths.sum(),)
        and lengths.shape == log_mass.shape
        and np.isfinite(log_mass).all()
        and (lengths > 0).all()
        and len(arms) == len(set(arms)) > 0
    ):
        raise ValueError("wrong formula or score layout")
    off = np.repeat(log_mass, lengths)
    energy = native.astype(np.float64, copy=False)
    scaled = energy * coeff + off
    joint = scaled + public + graph
    if not np.isfinite(joint).all():
        raise ValueError("nonfinite joint score")
    result = {}
    for name in arms:
        if adjustment is not None and name in adjustment:
            inc = adjustment[name]
            if inc.shape != log_mass.shape or not np.isfinite(inc).all() or name in ARMS:
                raise ValueError("invalid or ambiguous correction")
            value = joint + np.repeat(inc, lengths)
            result[name] = value, value
        else:
            if name == "late":
                gate = energy + off
            elif name == "public":
                gate = scaled + public
            elif name == "graph":
                gate = scaled + graph
            elif name == "full":
                gate = joint
            else:
                raise ValueError("unknown gate")
            result[name] = gate, joint
    return result


def order(bank, layout, z, graph, public, coeff, skeleton, resolve, *, arms=ARMS, depth=128, adjustment=None):
    """Select over *every* eligible physical representative.

    Return (arrays, audit). Arrays have axes [gate, owner, retained] in stable
    selection order. Final decision score is 'scores', and 'gate' is the price
    used to select. They agree for the full gate. A dict of additional, named
    log-mass offsets can be supplied over the complete raw routes axis.
    """
    n = len(bank.ids)
    routes = bank.search.routes
    if not (
        graph.shape == (layout.offsets[-1],)
        and z.ndim == 2
        and z.shape[1:] == graph.shape
        and public.ndim == 1
        and len(public) == len(skeleton)
        and np.isscalar(coeff)
        and np.isfinite(coeff)
        and depth > 0
    ):
        raise ValueError("unaligned sweep axes")
    if adjustment is None:
        adjustment = {}
    if not (
        set(arms) - set(ARMS) == set(adjustment)
        and all(x.shape == routes.owner.shape for x in adjustment.values())
    ):
        raise ValueError("wrong route correction axis")
    outputs = {
        k: np.full((len(arms), n, depth), -1 if np.issubdtype(dt, np.integer) else 0, dt)
        for k, dt in FIELDS.items()
    }
    active = layout.routes
    mass = np.log(routes.probability[active]) - np.log(routes.visible[active])
    local = public[bank.sid]
    start = layout.starts - layout.slot[:-1]
    pending = {i: list(range(len(arms))) for i in range(n)}
    banned = {}
    passes = 0
    while pending:
        passes += 1
        for i, chosen in pending.items():
            a, b = layout.offsets[i : i + 2]
            sl = slice(*layout.route_off[i : i + 2])
            groups = active[sl]
            widths = routes.visible[groups]
            compact = np.arange(a, b) + np.repeat(start[sl], widths)
            values = prices(
                z[0, a:b],
                graph[a:b],
                local[compact],
                float(coeff),
                widths,
                mass[sl],
                arms=tuple(arms[j] for j in chosen),
                adjustment={k: v[groups] for k, v in adjustment.items()},
            )
            stop = layout.slot[sl.start + 1 : sl.stop + 1]
            for j in chosen:
                gate, final = values[arms[j]]
                p = rank.prefix(gate, depth, banned.setdefault((j, i), set()))
                pos = p + a
                g = np.searchsorted(stop, pos, side="right")
                for key, x in (
                    ("positions", pos),
                    ("sid", bank.sid[compact[p]]),
                    ("groups", routes.group[groups[g]]),
                    ("scores", final[p]),
                    ("gate", gate[p]),
                    ("native", z[0, pos]),
                ):
                    out = outputs[key][j, i]
                    out[: len(p)] = x
                    if len(p) < depth:
                        out[len(p) :] = -1 if key in ("positions", "sid", "groups") else 0
        again, ambiguous = rank.repeats(outputs["sid"].reshape(-1, depth), skeleton, resolve)
        pending = {}
        for ij, k in again:
            j, i = divmod(ij, n)
            missing = int(outputs["positions"][j, i, k] - layout.offsets[i])
            if missing < 0 or missing in banned[j, i]:
                raise ValueError("failed to refill duplicate structure")
            banned[j, i].add(missing)
            pending.setdefault(i, set()).add(j)
    return outputs, dict(passes=passes, ambiguous=ambiguous, removed=sum(map(len, banned.values())))
