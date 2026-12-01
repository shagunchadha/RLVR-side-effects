"""exp.analysis.f3_audit: cap-hit definitions and arm labels."""
from exp.analysis import f3_audit as F


def test_capped_mask_by_finish_reason_then_n_new_then_n_tokens():
    assert F.capped_mask([{"finish_reason": "length"}, {"finish_reason": "stop"}], {}) == [True, False]
    assert F.capped_mask([{"n_new": 3000}, {"n_new": 2999}], {"cap": 3000}) == [True, False]
    assert F.capped_mask([{"n_tokens": 16000}, {"n_tokens": 15999}], {"max_tokens": 16000}) == [True, False]


def test_tally_accumulates_and_arms():
    out = {}
    F.tally(out, ("B7", "a"), 16000, [True, False])
    F.tally(out, ("B7", "a"), 16000, [True])
    assert out[("B7", "a")] == (16000, 3, 2)
    assert F.arm_of("B1", "rlvr__sys-own", {"sampling": '{"override": {"temperature": 0.7}}'}).endswith("(bridge 0.7/0.9)")
    assert F.arm_of("B1", "rlvr__sys-own", {"sampling": '{"override": {}}'}) == "rlvr__sys-own"
    assert F.arm_of("PH", "dpo", {"prefix_src": "rlvr", "cont_ckpt": "dpo"}) == "prefix rlvr -> dpo"


def test_b6_pos_note_superseded():
    assert "superseded by F1" in F.note("B6", "pos__rlvr")
    assert F.note("B6", "cal__rlvr") == ""
