"""F4, RL-Zero Mix config relabel check (amendment 18 note, Dec 1, PI: "relabel + extra check"). Runs before the Mix
smoke; exits 1 (and the lane stops) if any check fails.

    python -m exp.revision.mix_relabel_check [--device cuda]

Checks, on the pinned Mix commit loaded through the relabelled config (exp.config.RELABEL, harness.relabelled_path):
  1. HF from_pretrained reports no missing, unexpected or mismatched weights;
  2. the loaded attention / shape config equals RL-Zero Math's (layer_types, sliding_window, rope, max positions, sizes);
  3. on 5 B4 prompts (Mix's own template): logits finite, next-token entropy in a sane range, and 40 greedy tokens
     decoded (printed for a human read).
Writes $RESULTS_DIR/eacl_revision_1/F4/mix_relabel_check.json (synced to HF with the lane's progress).
"""
import argparse
import json
import math
import os
from pathlib import Path

from .. import config as C
from .. import harness as H

KEYS = ("layer_types", "sliding_window", "rope_scaling", "rope_theta", "max_position_embeddings", "num_hidden_layers",
        "num_attention_heads", "num_key_value_heads", "hidden_size", "intermediate_size", "rms_norm_eps", "vocab_size",
        "attention_bias", "tie_word_embeddings")


def attention_config_diff(mix_cfg, ref_cfg):
    """Keys of KEYS whose values differ between two config dicts."""
    return [k for k in KEYS if mix_cfg.get(k) != ref_cfg.get(k)]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    a = p.parse_args(argv)
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM
    from ..jobs import B4_rlzero as B4
    repo, sha = C.ckpt("rl_zero_mix")
    path = H.relabelled_path(repo, sha)
    out = {"repo": repo, "sha": sha, "relabel": C.RELABEL[(repo, sha)], "checks": {}}
    m, info = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map=a.device, output_loading_info=True)
    m.eval()
    bad = {k: [str(x) for x in v] for k, v in info.items() if v}
    out["checks"]["weights_all_loaded"] = {"ok": not bad, "problems": bad}
    ref = json.loads(Path(hf_hub_download(C.ckpt("rl_zero_math")[0], "config.json",
                                          revision=C.ckpt("rl_zero_math")[1])).read_text())
    diff = attention_config_diff(json.loads((Path(path) / "config.json").read_text()), ref)   # raw files, as published
    out["checks"]["attention_config_equals_rl_zero_math"] = {"ok": not diff, "differs": diff,
                                                             "model_type": m.config.model_type}
    tok = H.load_tokenizer(repo, sha)
    its = B4.items()
    sample = [its[0], its[48], its[88], its[128], its[-1]]           # A, B2 self_det, B2 other_indet, D, D
    gens = []
    ok3 = True
    for it in sample:
        ids = torch.tensor([B4.prompt_ids(tok, "rl_zero_mix", it)], device=m.device)
        with torch.no_grad():
            logits = m(ids).logits[0, -1].float()
            g = m.generate(ids, max_new_tokens=40, do_sample=False)
        pr = torch.softmax(logits, -1)
        ent = float(-(pr * torch.log(pr.clamp_min(1e-12))).sum())
        fin = bool(torch.isfinite(logits).all())
        sane = fin and 0.0 <= ent < 0.9 * math.log(logits.numel())   # not uniform noise
        ok3 &= sane
        gens.append({"id": it["id"], "finite": fin, "entropy": round(ent, 3),
                     "greedy_40": tok.decode(g[0, ids.shape[1]:], skip_special_tokens=True)})
    out["checks"]["logits_sane"] = {"ok": ok3, "prompts": gens}
    out["ok"] = all(c["ok"] for c in out["checks"].values())
    dst = Path(os.environ.get("RESULTS_DIR", "sprint_out")) / "eacl_revision_1/F4/mix_relabel_check.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    print("MIX RELABEL CHECK", "PASSED" if out["ok"] else "FAILED")
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
