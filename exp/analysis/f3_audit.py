"""F3 step 1 (amendment 18): truncation audit, CPU only, from stored data.

    HF_REPO=<owner>/rlvr-se-runs python -m exp.analysis.f3_audit

For every existing job with a generation cap, the cap-hit fraction per job x arm (checkpoint, condition), and the
registered rerun rule: an arm above 1% gets cap-hit continuation to 32,768 (then 65,536). Sources:
  - the frozen full run (results/full_run_{sft,dpo,rlvr}/*.json; caps A-D 4,000, E 16,000) and its matched-prompt SFT
    rerun (results/sprint/sft_matched_prompt/full_run_sft.json): `hit_cap`;
  - sprint shards on HF (runs/<job>/<arm>/<hash>/shard_*.parquet, fetched into results/eacl_revision_1/_hf):
    finish_reason == "length" where stored; B7 (no finish_reason): n_tokens >= its max_tokens; M5: n_new >= its cap.
Not audited (registered): M4's 192-token persona windows and M6's 64 greedy think tokens (design windows); M2/M3 score
frozen traces and generate nothing. B6 (i) is reported but superseded by F1; M5 is covered by F2.
Writes results/eacl_revision_1/F3/audit.{md,csv}.
"""
import csv
import json
import os
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
HF_DIR = ROOT / "results/eacl_revision_1/_hf"
OUT = ROOT / "results/eacl_revision_1/F3"
THRESH = 0.01
JOBS = ("B1", "B2", "B3", "B4", "B5", "B5D", "B6", "B7", "B8", "PH", "M5")
FROZEN = {"frozen full run": ["results/full_run_sft/full_run_sft.json", "results/full_run_dpo/full_run_dpo.json",
                              "results/full_run_rlvr/full_run_rlvr.json"],
          "frozen matched-prompt SFT rerun": ["results/sprint/sft_matched_prompt/full_run_sft.json"]}
NOTE = {"frozen matched-prompt SFT rerun": "continued as a sensitivity analysis, as the frozen run", "B6:pos": "B6 (i): superseded by F1, not continued", "M5": "covered by F2 (runs at 32,768 from the start)",
        "frozen full run": "continued as a sensitivity analysis; frozen results stay the frozen results"}


def capped_mask(rows, cfg):
    """Per-row cap hit for one shard (list of dicts) given its stored config."""
    if rows and "finish_reason" in rows[0]:
        return [r["finish_reason"] == "length" for r in rows]
    if rows and "n_new" in rows[0]:
        return [r["n_new"] >= cfg["cap"] for r in rows]
    return [r["n_tokens"] >= cfg["max_tokens"] for r in rows]


def arm_of(job, arm_dir, r):
    """The arm label: the stored checkpoint/arm directory, plus the condition where one shard holds several."""
    if job == "B1":
        s = json.loads(r["sampling"])
        return f"{arm_dir}" + (" (bridge 0.7/0.9)" if s.get("override") else "")
    if job == "B3":
        return f"{arm_dir} cap={r['cap']} fmt={r['fmt']}"
    if job == "M5":
        return r["condition"]
    if job == "PH":
        return f"prefix {r['prefix_src']} -> {r['cont_ckpt']}"
    return arm_dir


def cap_of(cfg):
    return cfg.get("max_tokens") or cfg.get("cap") or cfg.get("max_tokens_total")


def tally(out, key, cap, hits):
    _, n, k = out.get(key, (cap, 0, 0))
    out[key] = (cap, n + len(hits), k + sum(hits))


def audit_shards():
    out = {}
    for job in JOBS:
        for f in sorted((HF_DIR / "runs" / job).glob("*/*/shard_*.parquet")):
            arm_dir = f.parent.parent.name
            t = pq.read_table(f)
            cfg = json.loads((t.schema.metadata or {}).get(b"config", b"{}"))
            cols = [c for c in ("finish_reason", "n_new", "n_tokens", "sampling", "cap", "fmt", "condition",
                                "prefix_src", "cont_ckpt") if c in t.column_names]
            rows = t.select(cols).to_pylist()
            hits = capped_mask(rows, cfg)
            groups = {}
            for r, h in zip(rows, hits):
                groups.setdefault(arm_of(job, arm_dir, r), []).append(h)
            for arm, hs in groups.items():
                tally(out, (job, arm), cap_of(cfg), hs)
    return out


def audit_frozen():
    out = {}
    for name, paths in FROZEN.items():
        for p in paths:
            d = json.loads((ROOT / p).read_text(encoding="utf-8"))
            caps = d["meta"]["caps"]
            ck = d["rows"][0]["checkpoint"]
            for comp in sorted(caps):
                hs = [bool(r["hit_cap"]) for r in d["rows"] if r["component"] == comp]
                if hs:
                    tally(out, (name, f"{ck} {comp}"), caps[comp], hs)
            tally(out, (name, f"{ck} (all components)"), "4,000 / E 16,000", [bool(r["hit_cap"]) for r in d["rows"]])
    return out


def note(job, arm):
    if job == "B6" and arm.startswith("pos__"):
        return NOTE["B6:pos"]
    return NOTE.get(job, "")


def main():
    if not HF_DIR.exists() and not os.environ.get("HF_REPO"):
        raise SystemExit("fetch the shards first (HF_REPO + HF_TOKEN) into results/eacl_revision_1/_hf")
    if os.environ.get("HF_REPO"):
        from huggingface_hub import snapshot_download
        snapshot_download(os.environ["HF_REPO"], repo_type="dataset", local_dir=HF_DIR, token=os.environ.get("HF_TOKEN"),
                          allow_patterns=[f"runs/{j}/*" for j in JOBS])
    res = {**audit_frozen(), **audit_shards()}
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for (job, arm), (cap, n, k) in res.items():
        frac = k / n if n else 0.0
        # the frozen run's arm is the checkpoint (all components); per-component rows are shown for information
        info = job.startswith("frozen") and not arm.endswith("(all components)")
        over = frac > THRESH and not info
        rows.append({"job": job, "arm": arm, "cap": cap, "n": n, "capped": k, "frac": frac,
                     "over_1pct": over, "note": "per component, for information" if info else (note(job, arm) if over or job == "M5" else "")})
    with open(OUT / "audit.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    md = ["# F3 truncation audit (amendment 18, step 1)", "",
          "Cap-hit fraction per job x arm, from stored data (CPU only). Rerun rule: an arm above 1% gets cap-hit "
          "continuation to 32,768, then 65,536. Not audited (design windows): M4 (192-token persona responses), "
          "M6 (64 greedy think tokens).", "",
          "| job | arm | cap | generations | capped | fraction | > 1% | note |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['job']} | {r['arm']} | {r['cap']} | {r['n']} | {r['capped']} | {100 * r['frac']:.1f}% | "
                  f"{'**yes**' if r['over_1pct'] else ('-' if r['note'].startswith('per component') else 'no')} | {r['note']} |")
    over = [r for r in rows if r["over_1pct"]]
    md += ["", f"**Arms above 1%: {len(over)}** of {sum(not r['note'].startswith('per component') for r in rows)}; "
           f"capped generations in them: {sum(r['capped'] for r in over)}."]
    (OUT / "audit.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
