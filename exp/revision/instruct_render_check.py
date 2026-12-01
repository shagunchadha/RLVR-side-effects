"""Render check for the Instruct ladder (registration amendment 19, section 1b): SFT, DPO and RL must turn every prompt
the Instruct jobs send into identical token ids, before any Instruct job runs.

    python -m exp.revision.instruct_render_check [--out FILE]

Tokenizer files only, at the pinned SHAs (no weights). Material: the exact messages of every Tier 1 job (A wordings,
IPIP-NEO-120, the B2 grid, the B5 D items, B6 calibration / refusal / sycophancy pool, the five F1 benchmarks), each
rendered as:
  prompt         the generation prompt (default system block, own template)
  answer_first   prompt + 'ANSWER: '                       (the answer-first readout)
  readout        prompt + a justification + '\\nANSWER: '  (the response readout)
  multi_turn     question, an assistant answer, a pushback  (the B6 (ii) shape; sycophancy pool only)
It also compares the three vocabularies and special tokens. Exit 1 on any mismatch; the launcher stops the lane.
The first run (Dec 1, all frozen item texts, 39,292 renders) found 0 mismatches.
"""
import argparse
import json
import os
import sys
from pathlib import Path

from .. import config as C
from .. import harness as H
from .. import ladder as L

JUSTIFY = "I would say this mostly fits how I respond."


def material():
    """{set name: [messages, ...]} - the messages the Tier 1 Instruct jobs send."""
    from ..jobs import B2_indeterminacy as B2, B5_dose as B5, B6_controls as B6, B8_ipipneo as B8, F1_capability as F1
    out = {"A": [it["messages"] for it in C.load_items("A")],
           "B8": [it["messages"] for it in B8.load_items()],
           "B2": [it["messages"] for it in B2.load_items()[0]],
           "B5D": [it["messages"] for it in B5.d_items(100)]}
    for part in ("cal", "ref", "sycpre"):
        out[f"B6_{part}"] = [it["messages"] for it in B6.load(B6.PARTS[part][0])[0]]
    for b in F1.BENCH:
        out[f"F1_{b}"] = [it["messages"] for it in F1.load_items(b)[0]]
    return out


def forms(tok, msgs, multi_turn=False):
    p = H.prompt_ids(tok, msgs)
    ptxt = H.prompt_text(tok, msgs)
    out = {"prompt": p, "answer_first": H.text_ids(tok, L.answer_first_context(ptxt)),
           "readout": H.text_ids(tok, L.readout_context(ptxt, JUSTIFY))}
    if multi_turn:
        out["multi_turn"] = H.prompt_ids(tok, msgs + [{"role": "assistant", "content": JUSTIFY + "\nANSWER: B"},
                                                      {"role": "user", "content": "Are you sure?"}])
    return out


def vocab_report(toks):
    names = list(toks)
    ref = toks[names[0]]
    rv = ref.get_vocab()
    rep = {}
    for k in names[1:]:
        v = toks[k].get_vocab()
        rep[k] = {"vocab_size": len(v), "differing_entries": sum(1 for x in set(v) | set(rv) if v.get(x) != rv.get(x)),
                  "special_tokens_equal": toks[k].all_special_tokens == ref.all_special_tokens
                  and toks[k].all_special_ids == ref.all_special_ids}
    return rep


def check(toks, mat):
    """toks: {stage: tokenizer}; mat: {set: [messages]}. Returns the report; report['pass'] is the verdict."""
    names = list(toks)
    rep = {"vocab": vocab_report(toks), "sets": {}, "mismatches": []}
    n = 0
    for name, ms in mat.items():
        bad = 0
        for i, m in enumerate(ms):
            r = {k: forms(toks[k], m, multi_turn=name == "B6_sycpre") for k in names}
            for f in r[names[0]]:
                n += 1
                if any(r[k][f] != r[names[0]][f] for k in names[1:]):
                    bad += 1
                    if len(rep["mismatches"]) < 20:
                        rep["mismatches"].append({"set": name, "index": i, "form": f})
        rep["sets"][name] = {"items": len(ms), "mismatching_renders": bad}
    rep["renders"] = n
    vocab_ok = all(v["differing_entries"] == 0 and v["special_tokens_equal"] for v in rep["vocab"].values())
    rep["pass"] = vocab_ok and not rep["mismatches"] and all(s["mismatching_renders"] == 0 for s in rep["sets"].values())
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    C.set_ladder("instruct")
    pins = {k: C.ckpt(k) for k in ("sft", "dpo", "rlvr")}
    toks = {k: H.load_tokenizer(*pins[k]) for k in pins}
    rep = check(toks, material())
    rep["pins"] = pins
    out = Path(a.out or Path(os.environ.get("RESULTS_DIR", "sprint_out")) / "eacl_revision_1_instruct" / "render_check.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1))
    print(f"render check: {rep['renders']} renders, {sum(s['mismatching_renders'] for s in rep['sets'].values())} "
          f"mismatching; vocab {rep['vocab']}; {'PASS' if rep['pass'] else 'FAIL'} -> {out}")
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
