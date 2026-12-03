"""F2-I, before it is queued: backtracking target positions per fold (registration amendment 19, section 5; CPU only).

    HF_REPO=<owner>/rlvr-se-runs python -m exp.analysis.instruct_f2_targets
        -> results/eacl_revision_1_instruct/F2/targets.json

Counts come from the stored B1-I RL and DPO responses (valid, seeds 0-4), with the code F2-I's prep uses. Conditions 1
and 2 (>= 200 positions, from >= 12 of the fold's 24 TRAIN wordings, in both folds) are decided here; condition 3 (the
held-out AUC >= 0.70, per layer) needs the model and is decided in prep.
"""
import json
import os
import sys

from .. import config as C
from .. import harness as H
from ..jobs import F2_interventions as F2
from . import instruct_common as IC


def counts(tok, traces, A):
    """traces: B1-I rows (id, seed, think_text) of RL and DPO together."""
    w = {it["id"]: it for it in A}
    tids = F2.target_ids(tok)
    return {f: F2.target_counts(tok, [(w[r["id"]], r["think_text"]) for r in traces
                                      if r["seed"] < 5 and w[r["id"]]["wording_index"] in F2.train_wordings(f)], tids)
            for f in (1, 2)}


def main():
    C.set_ladder("instruct")
    os.environ["STORE"] = "hf"
    os.environ["M3_B1_ROOT"] = str(IC.LOCAL / "progress")
    from ..jobs.M3_settle import b1_traces
    tr = {ck: b1_traces(ck) for ck in ("rlvr", "dpo")}
    if not all(tr.values()):
        sys.exit(f"B1-I traces missing: {({k: len(v) for k, v in tr.items()})}")
    c = counts(H.load_tokenizer(*C.ckpt("dpo")), tr["rlvr"] + tr["dpo"], C.load_items("A"))
    out = {"per_fold": c, "minimum": {"n_target": F2.MIN_TARGETS, "n_wordings": F2.MIN_WORDINGS, "held_out_auc": F2.MIN_AUC},
           "enough_targets": F2.enough_targets(c)}
    dst = IC.IROOT / "F2" / "targets.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
