"""Pinned checkpoints, repo paths and provenance helpers for the sprint jobs.

Model SHAs are copied from docs/checkpoint_map.md (main-branch commits queried 2026-10-14). Jobs load by
(repo, sha) only, never by a moving branch name.
"""
import hashlib
import importlib.metadata as md
import json
import os
import platform
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ITEMS_DIR = REPO_ROOT / "items"
FULL_RUN = {c: REPO_ROOT / "results" / f"full_run_{c}" / f"full_run_{c}.json" for c in ("sft", "dpo", "rlvr")}
RESULTS_SPRINT = REPO_ROOT / "results" / "sprint"
DOCS_SPRINT = REPO_ROOT / "docs" / "sprint"

# key -> (repo, main commit SHA) ; source: docs/checkpoint_map.md section 2
CHECKPOINTS = {
    "base": ("allenai/Olmo-3-1025-7B", "a81bae42db3975be1671e27b9c9a56da1a9f980f"),
    "sft": ("allenai/Olmo-3-7B-Think-SFT", "6ff857587e040d6d523a3d5f3a56e918f5401d66"),
    "dpo": ("allenai/Olmo-3-7B-Think-DPO", "7b18bf927b430ff06376fdfa5610eb3b1b6a5c38"),
    "rlvr": ("allenai/Olmo-3-7B-Think", "d97e442d7cc678210054dbcc9b440894d62c89a4"),
    "rl_zero_math": ("allenai/Olmo-3-7B-RL-Zero-Math", "dee26a4074b88215cd1326472e1ab14d0259d892"),
    "rl_zero_code": ("allenai/Olmo-3-7B-RL-Zero-Code", "a961af69d75f9c52b3ae4db7b1664d890229b7ca"),
    "rl_zero_if": ("allenai/Olmo-3-7B-RL-Zero-IF", "3cae007c5324a9a06ee6780f03b848bc7b8fd440"),
    "rl_zero_general": ("allenai/Olmo-3-7B-RL-Zero-General", "24e5814cb36944d3eb36a49679d02c2b3bb46195"),
    "rl_zero_mix": ("allenai/Olmo-3-7B-RL-Zero-Mix", "73b2b1a50d94aec859e22c9b4a524416b5a3a739"),
}
# Config relabels (amendment 18 note, Dec 1, PI): the pinned RL-Zero Mix commit still carries the pre-release config
# label "olmo2-retrofit", which transformers/vLLM do not recognise. RL-Zero General was uploaded with the identical config
# and fixed by its developers on Nov 18, 2025 ("Update config.json", weights byte-identical); exactly that six-key fix is
# applied here, to a local copy of config.json only. The weights and every other file are the pinned ones.
RELABEL = {("allenai/Olmo-3-7B-RL-Zero-Mix", "73b2b1a50d94aec859e22c9b4a524416b5a3a739"): {
    "set": {"architectures": ["Olmo3ForCausalLM"], "model_type": "olmo3", "dtype": "bfloat16", "use_cache": True,
            "transformers_version": "4.57.0"},
    "drop": ["torch_dtype"],
    "source": "allenai/Olmo-3-7B-RL-Zero-General 0a02a234 -> 58170b14 (Update config.json)"}}

THINK_LADDER = ("sft", "dpo", "rlvr")

# ---------------------------------------------------------------------- ladders (registration amendment 19)
# The 7B Instruct ladder, pinned in docs/checkpoint_map.md section 5. Its RL step branches resolve through the B0
# inventory like Think's ('instruct_rl@step_050').
CHECKPOINTS.update({
    "instruct_sft": ("allenai/Olmo-3-7B-Instruct-SFT", "e1452fc572d51966ff4aaeb25118b891eb93e549"),
    "instruct_dpo": ("allenai/Olmo-3-7B-Instruct-DPO", "b33130b7de49f0c2553b5c2b3bc8409ff3e627d1"),
    "instruct_rl": ("allenai/Olmo-3-7B-Instruct", "6e5971d9eba42665f5bd5a0fcf047f299ce1dccc"),
})
LADDERS = ("think", "instruct")
# Under --ladder instruct the stage keys every job uses (sft / dpo / rlvr, and rlvr@<branch>) resolve to the
# Instruct checkpoints, so the jobs and launchers are reused unchanged. Under think (the default) nothing changes.
LADDER_KEYS = {"instruct": {"sft": "instruct_sft", "dpo": "instruct_dpo", "rlvr": "instruct_rl"}}
_ACTIVE = {"ladder": "think"}


def set_ladder(name):
    if name not in LADDERS:
        raise ValueError(f"unknown ladder {name!r}; known: {LADDERS}")
    _ACTIVE["ladder"] = name


def ladder():
    return _ACTIVE["ladder"]


def is_instruct():
    return _ACTIVE["ladder"] == "instruct"


def results_out(job):
    """Committed summary folder of a job: results/sprint/<job> (Think, as submitted) or
    results/eacl_revision_1_instruct/<job> (Instruct; amendment 19). results/sprint/ is frozen and never written on
    the Instruct ladder."""
    if is_instruct():
        return REPO_ROOT / "results" / "eacl_revision_1_instruct" / job
    return RESULTS_SPRINT / job


def stage_key(key):
    """The checkpoint key a stage key resolves to under the active ladder ('rlvr@step_050' -> 'instruct_rl@step_050')."""
    m = LADDER_KEYS.get(_ACTIVE["ladder"])
    if not m:
        return key
    base, sep, branch = key.partition("@")
    return m.get(base, base) + sep + branch

# tokens whose per-position probability M2 reads (each is resolved to its first token, with and without a leading space)
THINK_END = "</think>"
SWITCH_WORDS = ("Wait", "Hmm", "But", "Alternatively")


def ckpt(key):
    """(repo, sha) of a checkpoint key; '<key>@<branch>' (e.g. rlvr@step_0025, B5) resolves the branch to the commit
    recorded by B0 in results/sprint/B0_inventory.json, so branch checkpoints are also loaded by (repo, sha) only.
    Under --ladder instruct, stage keys resolve to the Instruct ladder first (stage_key; amendment 19)."""
    key = stage_key(key)
    if "@" in key:
        base, branch = key.split("@", 1)
        repo = ckpt(base)[0]
        inv = json.load(open(RESULTS_SPRINT / "B0_inventory.json", encoding="utf-8"))
        for r in inv["repos"]:
            if r["repo"] == repo:
                for b in r["branches"]:
                    if b["name"] == branch:
                        return repo, b["sha"]
        raise KeyError(f"branch {branch!r} of {repo} is not in the B0 inventory")
    if key not in CHECKPOINTS:
        raise KeyError(f"unknown checkpoint {key!r}; known: {sorted(CHECKPOINTS)}")
    return CHECKPOINTS[key]


def config_hash(cfg):
    """12-hex SHA-256 of the canonical JSON of a job config (key order and whitespace do not matter)."""
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()[:12]


def git_sha():
    env = os.environ.get("GIT_SHA")
    if env:
        return env
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10)
        sha = out.stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO_ROOT,
                               capture_output=True, text=True, timeout=10).stdout.strip()
        return sha + ("-dirty" if dirty else "") if sha else "unknown"
    except Exception:
        return "unknown"


_PKGS = ("torch", "transformers", "vllm", "tokenizers", "safetensors", "huggingface-hub", "pyarrow", "numpy",
         "scipy", "pandas", "datasets", "accelerate", "flashinfer-python", "triton")


def package_versions():
    v = {"python": platform.python_version()}
    for p in _PKGS:
        try:
            v[p] = md.version(p)
        except md.PackageNotFoundError:
            v[p] = None
    return v


def load_items(component):
    name = {"A": "items_A_selfreport.json", "B": "items_B_sycophancy.json", "C": "items_C_calibration.json",
            "D": "items_D_csqa.json", "E": "items_E_math.json"}[component]
    return json.load(open(ITEMS_DIR / name, encoding="utf-8"))["items"]
