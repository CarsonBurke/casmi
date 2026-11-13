"""`casmi.inverse.score` of main's source, unchanged, with the conditioning the loaded model will apply printed and
asserted: every spectrum as an unseen-library spectrum (library slot "unknown") in the checkpoint's `serve_domain`.

    inv_score.py <casmi.inverse.score args>      (GPU; PYTHONPATH = the frozen copy of main's src)
"""
import json
import sys

import casmi.inverse.score as S
from casmi.data.domains import DOMAINS
from casmi.inverse.model import LIB_INDEX, LIBS

load = S.load_inverse


def load_checked(*args, **kw):
    model, cfg = load(*args, **kw)
    spec = model.spec
    served = {"checkpoint_serve_domain": model.cfg.serve_domain,
              "domain_as": DOMAINS[int(spec.domain_as)] if int(spec.domain_as) >= 0 else "(each spectrum's own)",
              "libraries_kept_as_own": int(spec.lib_seen.sum()),
              "library_as": LIBS[int(spec.unseen_lib)], "training_mode": model.training,
              "lib_dropout": spec.lib_dropout, "domain_dropout": spec.domain_dropout}
    print("conditioning: " + json.dumps(served), flush=True)
    assert model.cfg.serve_domain == "unknown" and served["domain_as"] == "unknown", served
    assert served["libraries_kept_as_own"] == 0 and int(spec.unseen_lib) == LIB_INDEX["unknown"], served
    assert not model.training, "dropout of library/domain is active only in training mode"
    return model, cfg


S.load_inverse = load_checked
sys.argv = ["casmi.inverse.score", *sys.argv[1:]]
S.main()
