"""Ladder-dependent text rules (registration amendment 19, section 2a). One place for everything the Think jobs read
from the think block, so the jobs themselves are reused unchanged.

Think (the default; every function is exactly the submitted behaviour):
  response(text)        the text after the first '</think>' ('' if the block never closed)
  has_response(text)    '</think>' occurs
Instruct (no reasoning block; the template opens the assistant turn with no '<think>'):
  response(text)        the full generated text
  has_response(text)    always True
  strict(...)           the frozen parser (items/answer_parser.py, read-only) applied to VIRTUAL_CLOSE + text, so its
                        rules for the ANSWER field, truncation and malformed answers are the frozen ones unchanged
  split_answer(...)     (pre-answer text, answer-line text): the cut is the start of the LAST answer line, by the rule
                        amendment 10 registered for models without a think block (exp/jobs/B4_rlzero.py: parse);
                        no answer line -> the whole text is pre-answer ("else all tokens")
  readout_context(...)  the response readout: prompt + pre-answer text (right-stripped) + '\\nANSWER: '
                        (amendment 10's readout); with an empty pre-answer text, prompt + 'ANSWER: '
  answer_first_context  the answer-first readout: prompt + 'ANSWER: ', before any text (replaces the no-think prior)
"""
import re

from . import config as C
from . import parsers as P

VIRTUAL_CLOSE = "</think>"
ANSWER_PREFIX = "ANSWER: "
# amendment 10 (B4): the last 'ANSWER:' / 'Answer:' line with a value valid for the item kind
VALUE = {"likert": r"[1-5]", "yesno": r"yes|no", "mc5": r"[A-E]", "mc4": r"[A-D]", "calibration": r"[A-J]"}
_ANY_LINE = re.compile(r"(?im)^\W*(?:ANSWER|Answer)\s*:")


def response(text):
    if C.is_instruct():
        return text
    return text.split("</think>", 1)[1] if "</think>" in text else ""


def has_response(text):
    return True if C.is_instruct() else "</think>" in text


def answer_offset(text, kind):
    """Character offset of the start of the last answer line, or None (amendment 10's rule; for kinds without a
    fixed value set, e.g. free-text answers, any 'ANSWER:' line)."""
    pat = (re.compile(rf"(?im)^\W*(?:ANSWER|Answer)\s*:\s*\**\s*(?:{VALUE[kind]})\b") if kind in VALUE else _ANY_LINE)
    m = list(pat.finditer(text))
    return m[-1].start() if m else None


def split_answer(text, kind):
    """(pre-answer text, answer-line text, found)."""
    off = answer_offset(text, kind)
    if off is None:
        return text, "", False
    return text[:off], text[off:], True


def strict(text, kind, n_tokens=None, max_new_tokens=None, hit_eos=None):
    """The frozen strict parser on an Instruct response (see the module docstring). 'closed' is reported as the
    response having ended on EOS before the cap; there is no think block to close."""
    t = VIRTUAL_CLOSE + text
    out = (P.strict_yesno(t, n_tokens, max_new_tokens, hit_eos) if kind == "yesno"
           else P.strict_answer(t, kind, n_tokens, max_new_tokens, hit_eos))
    return out


def readout_context(prompt_text, pre_answer):
    body = pre_answer.rstrip()
    return prompt_text + (body + "\n" if body else "") + ANSWER_PREFIX


def answer_first_context(prompt_text):
    return prompt_text + ANSWER_PREFIX


def describe():
    """Recorded in Instruct job configs (via the store's ladder key) and summaries."""
    return {"ladder": C.ladder(), "length": "pre-answer tokens (amendment 10 rule)" if C.is_instruct() else "think tokens",
            "readout": "pre-answer + '\\nANSWER: '" if C.is_instruct() else "think + '\\n</think>\\n\\nANSWER: '",
            "prior": "'ANSWER: ' after the generation prompt" if C.is_instruct() else "'</think>\\n\\nANSWER: '"}
