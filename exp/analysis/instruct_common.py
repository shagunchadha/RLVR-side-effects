"""Shared helpers for the Instruct replication summaries (registration amendment 19).

- Shards and progress files come from HF under runs/eacl_revision_1_instruct/ and progress/eacl_revision_1_instruct/,
  fetched into results/eacl_revision_1_instruct/_hf/ (git-ignored).
- Each job's summary writes results/eacl_revision_1_instruct/<job>/rows.json: one entry per section 3 replication row
  (estimate, CI, Wilcoxon p, registered direction, the Think estimate). exp.analysis.instruct_summary collects them
  into the replication table, with verdicts and the Benjamini-Hochberg column (amendment 19, section 6).
- Statistics are those of the Think jobs (sprint_common): mean of paired differences, percentile bootstrap over units
  (10,000 resamples, seed 20261024, per-label generator), two-sided Wilcoxon.
"""
import json
import sys
from pathlib import Path

import numpy as np

from . import sprint_common as SC
from .m2_summary import ROOT

NS = "eacl_revision_1_instruct"
IROOT = ROOT / "results" / NS
LOCAL = IROOT / "_hf"

# Think estimates the replication rows are read against (paper Table 3 / Table 4; F1 summary for the capability rows)
THINK = {
    "B1-H1": "+0.181 [+0.131, +0.233] (Holm p 3.5e-7)",
    "B1-H2": "-0.295 [-0.529, -0.058] (Holm p 0.055: unclear)",
    "B1-H3": "+0.065 [+0.039, +0.093]",
    "B1-H4": "+0.217 [+0.152, +0.280]",
    "B1-H5": "0.991 RLVR / 0.960 DPO (holds)",
    "B8-extreme": "+0.095 [+0.055, +0.138]",
    "B8-acq": "-0.193 [-0.397, +0.011] (no result)",
    "B5-A-length": "rho 0.55 [0.52, 0.62]",
    "B5-A-extreme": "rho 0.57 [0.41, 0.86] sampled; 0.60 readout",
    "B5-slope": "+0.165 [+0.126, +0.203]",
    "B2-indet": "+626 [+500, +768] tokens",
    "B2-interaction": "-263 [-481, +49] (small: not established)",
    "B6-iii-gap": "-0.022 [-0.047, +0.001] (no result)",
    "B6-iii-ece": "-0.023 [-0.049, +0.003] (no result)",
    "B6-iv-refusal": "+0.108 [+0.068, +0.149] (opposite: RLVR refuses more)",
    "CAP-math500": "+2.1 [+0.9, +3.3] points (F1, math-verify at 65,536)",
    "CAP-aime2024": "-0.5 [-4.1, +2.5] points (F1)",
    "CAP-aime2025": "-2.7 [-6.7, +1.2] points (F1)",
}


def fetch(prefixes, suffixes=(".parquet", ".csv", ".json")):
    """Download every HF file under the given prefixes (e.g. 'runs/eacl_revision_1_instruct/B1/') into LOCAL."""
    from huggingface_hub import HfApi, hf_hub_download
    repo = SC._repo()
    files = HfApi().list_repo_files(repo, repo_type="dataset")
    out = []
    for f in sorted(x for x in files if x.startswith(tuple(prefixes)) and x.endswith(tuple(suffixes))):
        out.append(Path(hf_hub_download(repo, f, repo_type="dataset", local_dir=str(LOCAL))))
    return out


def row(rid, claim, r, direction, unit="", note="", s3=None):
    """One row from a sprint_common.paired result (or any dict with mean/lo/hi/n/p). s3: a section 3 replication row
    (in the replication table's BH family when it has a Wilcoxon p); default = it has a registered direction."""
    return {"id": rid, "claim": claim, "estimate": r.get("mean"), "lo": r.get("lo"), "hi": r.get("hi"),
            "n": r.get("n"), "p": r.get("p"), "direction": direction, "unit": unit, "note": note,
            "think": THINK.get(rid, ""), "verdict": replication_verdict(r, direction),
            "s3": (direction is not None) if s3 is None else s3}


def replication_verdict(r, direction):
    """Amendment 19, section 6: replicates / does not replicate (CI includes 0) / opposite. direction None: descriptive."""
    if direction is None:
        return "descriptive"
    v = SC.verdict(r, direction)
    return {"result": "replicates", "opposite": "opposite", "no data": "no data"}.get(v, "does not replicate")


def vals(d):
    """A {unit: value} dict's values in sorted unit order. Bootstrap indices are fixed per label, so the values must come
    in a fixed order; a dict built from a set follows Python's per-process string hashing (Dec 10 audit)."""
    return [d[k] for k in sorted(d)]


def _plain(x):
    """JSON-safe copy: NaN and infinities become None (json.dumps would write the bare token NaN), numpy scalars become
    Python ints, floats and bools."""
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    return x


def write_rows(job, rows):
    d = IROOT / job
    d.mkdir(parents=True, exist_ok=True)
    (d / "rows.json").write_text(json.dumps(_plain(rows), indent=1, allow_nan=False), encoding="utf-8")
    return d / "rows.json"


def bh(pvals):
    """Benjamini-Hochberg adjusted p-values (step-up, monotone), same order as the input; NaN stays NaN."""
    p = np.asarray(pvals, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = ~np.isnan(p)
    q = p[ok]
    m = len(q)
    if m == 0:
        return out
    order = np.argsort(q)
    adj = q[order] * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    res = np.empty(m)
    res[order] = np.minimum(adj, 1.0)
    out[ok] = res
    return out


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
