"""exp.jobs.F2_m5repro: per-prompt patching on vLLM's flat token stream (CPU, fake tensors)."""
import numpy as np
import pytest

from exp.jobs import F2_m5repro as J


def test_segments():
    assert J.segments([0, 1, 2, 57, 0, 1, 130, 131]) == [(0, 3), (3, 4), (4, 6), (6, 8)]
    assert J.segments([5, 6, 0, 1]) == [(0, 2), (2, 4)]


def test_match_prompt():
    P = {"a": ((1, 2, 3, 4), None), "b": ((1, 2, 9, 9, 9), None)}
    assert J.match_prompt([1, 2, 3, 4], 0, P) == "a"
    assert J.match_prompt([9, 9], 3, P) == "b"            # chunk starting mid-prompt
    assert J.match_prompt([7], 4, P) is None              # a decode token
    with pytest.raises(SystemExit):
        J.match_prompt([1, 2], 0, P)                      # ambiguous


def test_patch_multi_flat_batch():
    torch = pytest.importorskip("torch")
    d = 4
    A = np.full((3, d), 1.0, np.float32)
    B = np.full((2, d), 2.0, np.float32)
    prompts = {"a": ((11, 12, 13), A), "b": ((21, 22), B)}
    st = {"patched": {}}
    # flat stream: a decode token of another request (pos 7), prompt b (0-1), prompt a (0-2), a decode at pos 1
    ids = torch.tensor([99, 21, 22, 11, 12, 13, 98])
    pos = torch.tensor([7, 0, 1, 0, 1, 2, 1])
    J._record_ids(st)(None, (ids,))
    h = torch.zeros(1, len(ids), d)
    out = J._patch_multi(st, prompts)(None, (), {"position_ids": pos[None]}, (h,))[0][0]
    assert out[0].abs().sum() == 0 and out[6].abs().sum() == 0      # decode tokens untouched
    assert torch.all(out[1:3] == 2.0) and torch.all(out[3:6] == 1.0)
    assert st["patched"] == {"b": 2, "a": 3}
    # a one-token decode step whose id happens to equal a prompt token at that position is not patched
    J._record_ids(st)(None, (torch.tensor([12]),))
    o2 = J._patch_multi(st, prompts)(None, (), {"position_ids": torch.tensor([[1]])}, (torch.zeros(1, 1, d),))
    assert o2[0].abs().sum() == 0
