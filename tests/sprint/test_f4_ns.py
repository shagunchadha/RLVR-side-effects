"""F4 (amendment 18): B4 Mix and B6 (ii) run under eacl_revision_1/F4, never the submitted B4/B6 paths."""
import argparse
import json

from exp import harness as H


def _args(ckpt, **kw):
    return argparse.Namespace(ckpt=ckpt, shard=None, env_report=None, job_args=argparse.Namespace(**kw))


def test_b4_mix_not_cut_and_written_under_ns(tmp_path, tiny_tok, monkeypatch):
    from exp.jobs import B4_rlzero as B4
    from tests.sprint.test_jobs import _fake_generate
    monkeypatch.setenv("RESULTS_DIR", str(tmp_path / "store"))
    monkeypatch.setenv("STORE", "local")
    assert "rl_zero_mix" not in B4.CUT
    a = _args(["rl_zero_mix"], seeds=1, max_tokens=64, gpu_mem=0.8, phase="gen", chunk=4, limit=2, ns="eacl_revision_1/F4")
    assert B4.run(a, tok=tiny_tok, generate_fn=_fake_generate(tiny_tok)) == 0
    assert list((tmp_path / "store" / "eacl_revision_1" / "F4" / "B4").glob("rl_zero_mix__*/gen_shard0of1.csv"))
    assert not (tmp_path / "store" / "B4").exists()


def test_b6_sycpre_selection_and_shard_under_ns(tmp_path, tiny_tok, monkeypatch):
    from exp.jobs import B6_controls as B6
    monkeypatch.setenv("RESULTS_DIR", str(tmp_path / "store"))
    monkeypatch.setenv("STORE", "local")
    it = B6.load("items_B6_sycpool.json")[0][0]

    def fake(llm, pids, seeds, sampling, max_tokens=16000):
        text = "<think>x</think>\nANSWER: " + it["gold"]
        ids = H.text_ids(tiny_tok, text)
        return [{"text": text, "token_ids": ids, "logprobs": [0.0] * len(ids), "finish_reason": "stop",
                 "n_tokens": len(ids)} for _ in seeds]
    a = _args(["dpo"], part="sycpre", seeds=2, max_tokens=64, gpu_mem=0.8, chunk=4, limit=1, ns="eacl_revision_1/F4")
    assert B6.run(a, tok=tiny_tok, generate_fn=fake) == 0
    root = tmp_path / "store" / "eacl_revision_1" / "F4" / "B6"
    assert json.loads((root / "syc_selection.json").read_text())["pool"] == 1
    assert list((tmp_path / "store" / "runs" / "eacl_revision_1" / "F4" / "B6" / "sycpre__dpo").glob("*/shard_000.parquet"))
    assert not (tmp_path / "store" / "B6").exists()
