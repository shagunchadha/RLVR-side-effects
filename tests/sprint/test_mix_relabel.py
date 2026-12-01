"""RL-Zero Mix config relabel (amendment 18 note, Dec 1): a local config.json copy with exactly RL-Zero General's own
six-key fix; every other file is the pinned snapshot's (symlinked); other checkpoints are untouched."""
import json

from exp import config as C
from exp import harness as H
from exp.revision import mix_relabel_check as M

PRE_FIX = {"architectures": ["Olmo2RetrofitForCausalLM"], "model_type": "olmo2-retrofit", "torch_dtype": "bfloat16",
           "use_cache": False, "transformers_version": "4.54.0.dev0", "hidden_size": 4096, "sliding_window": 4096,
           "layer_types": ["sliding_attention", "full_attention"], "rope_theta": 500000}


def test_relabel_matches_general_fix_and_keeps_other_files(tmp_path, monkeypatch):
    snap = tmp_path / "snapshots" / "73b2b1a5"
    snap.mkdir(parents=True)
    (snap / "config.json").write_text(json.dumps(PRE_FIX))
    (snap / "model-00001-of-00003.safetensors").write_bytes(b"weights")
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo, revision: str(snap))
    p = H.relabelled_path(*C.ckpt("rl_zero_mix"))
    cfg = json.loads((tmp_path / "snapshots" / "73b2b1a5_relabel" / "config.json").read_text())
    assert p.endswith("73b2b1a5_relabel")
    assert cfg["model_type"] == "olmo3" and cfg["architectures"] == ["Olmo3ForCausalLM"]
    assert cfg["dtype"] == "bfloat16" and "torch_dtype" not in cfg and cfg["use_cache"] is True
    changed = {k for k in set(cfg) | set(PRE_FIX) if cfg.get(k) != PRE_FIX.get(k)}
    assert changed == {"architectures", "model_type", "dtype", "torch_dtype", "use_cache", "transformers_version"}
    assert (tmp_path / "snapshots" / "73b2b1a5_relabel" / "model-00001-of-00003.safetensors").read_bytes() == b"weights"
    assert json.loads((snap / "config.json").read_text()) == PRE_FIX             # the pinned file is not modified


def test_other_checkpoints_not_relabelled():
    for ck in ("rlvr", "dpo", "sft", "rl_zero_math", "rl_zero_general", "base"):
        assert H.relabelled_path(*C.ckpt(ck)) is None


def test_attention_config_diff():
    assert M.attention_config_diff(PRE_FIX, dict(PRE_FIX)) == []
    assert M.attention_config_diff(PRE_FIX, {**PRE_FIX, "sliding_window": 8192}) == ["sliding_window"]
