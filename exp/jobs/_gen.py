"""Shared generation step for B1 and B3: build prompt ids, sample with vLLM (per-request seeds), parse, and return
row dicts. Kept separate so the CPU tests can substitute a fake generator."""
from .. import config as C
from .. import harness as H
from .. import ladder as L
from .. import parsers as P


def _row(r, p, o, max_tokens):
    """One request + its prompt ids + one generation dict -> the stored row (identical for both paths below).
    Instruct ladder (amendment 19, section 2a): no think block. The frozen parser runs on the response with a virtual
    close (exp/ladder.py), 'think_text' carries the pre-answer text (so every job's think_tokens column is the
    registered pre-answer length), 'post_text' the answer line onwards, and 'closed' = the response ended on EOS."""
    ended = o["finish_reason"] == "stop"
    if C.is_instruct():
        strict = L.strict(o["text"], r["kind"], o["n_tokens"], max_tokens, ended)
        think, post, _ = L.split_answer(o["text"], r["kind"])
        meta = {k: v for k, v in r.items() if k not in ("messages",)}
        return {**meta, "n_prompt_tok": len(p), "text": o["text"], "gen_token_ids": o["token_ids"],
                "lp_chosen": o["logprobs"], "n_tokens": o["n_tokens"], "finish_reason": o["finish_reason"],
                "closed": ended, "status": strict["status"], "answer_strict": strict["answer"],
                "think_text": think, "post_text": post}
    strict = (P.strict_yesno(o["text"], o["n_tokens"], max_tokens, ended) if r["kind"] == "yesno"
              else P.strict_answer(o["text"], r["kind"], o["n_tokens"], max_tokens, ended))
    think, post, closed = P.split_think(o["text"])
    meta = {k: v for k, v in r.items() if k not in ("messages",)}
    return {**meta, "n_prompt_tok": len(p), "text": o["text"], "gen_token_ids": o["token_ids"],
            "lp_chosen": o["logprobs"], "n_tokens": o["n_tokens"], "finish_reason": o["finish_reason"],
            "closed": closed, "status": strict["status"], "answer_strict": strict["answer"],
            "think_text": think if closed else None, "post_text": post if closed else None}


def run_requests(llm, tok, requests, sampling, max_tokens, generate_fn=None):
    """requests: list of dicts with keys 'messages', 'seed', 'kind' (parser kind) and any metadata to carry over.
    Returns one row per request with the generated text, ids, chosen-token logprobs and parsed fields."""
    gen = generate_fn or H.generate
    pids = [H.prompt_ids(tok, r["messages"]) for r in requests]
    outs = gen(llm, pids, [r["seed"] for r in requests], sampling, max_tokens=max_tokens)
    return [_row(r, p, o, max_tokens) for r, p, o in zip(requests, pids, outs)]


def run_requests_stream(llm, tok, requests, sampling, max_tokens, on_row, generate_fn=None, window=None):
    """The revision fast path (amendment 18, F0b): the same rows as run_requests, but all requests go through
    harness.generate_stream and on_row(row) is called as each generation finishes (for per-generation progress)."""
    pids = [H.prompt_ids(tok, r["messages"]) for r in requests]
    rows = [None] * len(requests)

    def done(i, o):
        rows[i] = _row(requests[i], pids[i], o, max_tokens)
        on_row(rows[i])

    H.generate_stream(llm, pids, [r["seed"] for r in requests], sampling, max_tokens=max_tokens, on_done=done,
                      window=window, generate_fn=generate_fn)
    return rows


def engine_cfg(a):
    """The config entry for the fast path (amendment 18 F0b; used by the Instruct jobs, amendment 19 section 2). Empty
    for the submitted path, so no submitted or Think config (or hash) changes."""
    eng = getattr(a, "engine", "submitted")
    if eng == "submitted":
        return {}
    return {"engine": {**H.engine_args(eng), "gpu_memory_utilization": a.gpu_mem, "generator": "generate_stream"}}


def generate_rows(llm, tok, batch, sampling, max_tokens, a, generate_fn=None, on_row=None):
    """Rows for a batch: run_requests on the submitted path, run_requests_stream on the fast path (one stream; on_row
    is called per finished generation). The rows are identical either way (tests/sprint/test_fastpath.py)."""
    if getattr(a, "engine", "submitted") == "submitted":
        rows = run_requests(llm, tok, batch, sampling, max_tokens, generate_fn)
        for r in rows:
            if on_row:
                on_row(r)
        return rows
    return run_requests_stream(llm, tok, batch, sampling, max_tokens, on_row or (lambda r: None), generate_fn)


def load_engine(repo, sha, max_model_len, a):
    fast = getattr(a, "engine", "submitted") != "submitted"
    return H.load_vllm(repo, sha, max_model_len=max_model_len, gpu_memory_utilization=a.gpu_mem,
                       engine=H.engine_args(a.engine) if fast else None)
