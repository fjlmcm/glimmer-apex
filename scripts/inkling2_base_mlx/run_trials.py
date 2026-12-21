"""Min/max affine trials that show where the model is sensitive.

usage: run_trials.py WORK N_EVAL NAME [NAME ...]
"""

import sys

from lab import Lab, affine

CORE = range(6, 18)


def where(layers=None, matrix=None, cfg=(3, 128)):
    def plan(layer, name):
        if layers is not None and layer not in layers:
            return None
        if matrix is not None and name != matrix:
            return None
        return cfg

    return plan


def non_expert(bits, only=None):
    def plan(path, module):
        if "_message_gate." in path:
            return False
        if only is not None and only not in path:
            return False
        if module.weight.shape[-1] % 64:
            return False
        return affine(bits, 64)

    return plan


EXPERT_TRIALS = {
    "e3g128": where(),
    "e3g64": where(cfg=(3, 64)),
    "e4g64": where(cfg=(4, 64)),
    "e2g64": where(cfg=(2, 64)),
    "pre3": where(layers=range(0, 6)),
    "core3": where(layers=CORE),
    "coda3": where(layers=range(18, 24)),
    "gu3": where(matrix="gate_up_proj"),
    "dn3": where(matrix="down_proj"),
    "l1819": where(layers=(18, 19)),
    "l2021": where(layers=(20, 21)),
    "l2223": where(layers=(22, 23)),
    "coda4": where(layers=range(18, 24), cfg=(4, 128)),
    "core2": where(layers=CORE, cfg=(2, 64)),
    "pre2": where(layers=range(0, 6), cfg=(2, 64)),
    "coda2": where(layers=range(18, 24), cfg=(2, 64)),
}
NON_EXPERT_TRIALS = {
    "ne8": non_expert(8),
    "ne6": non_expert(6),
    "ne5": non_expert(5),
    "ne4": non_expert(4),
    "head6": non_expert(6, "lm_head"),
    "head4": non_expert(4, "lm_head"),
    "embed4": non_expert(4, "embed_tokens"),
    "attn4": non_expert(4, "self_attn"),
    "attn6": non_expert(6, "self_attn"),
    "embed6": non_expert(6, "embed_tokens"),
}

work, n_eval, names = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
lab = Lab(work, n_eval)
for name in names:
    if name == "ref":
        lab.run_reference()
    elif name.startswith("build="):  # build=NAME=PATH[=MATRIX] scores a finished build's experts
        parts = name.split("=")
        lab.trial_build(parts[1], parts[2], parts[3] if len(parts) > 3 else None)
    elif name in EXPERT_TRIALS:
        lab.trial(name, EXPERT_TRIALS[name])
    elif name in NON_EXPERT_TRIALS:
        # This changes the model in place, so it is the last trial of a process.
        lab.quantize_non_expert(NON_EXPERT_TRIALS[name])
        lab.trial(name, lambda layer, mname: None)
        break
    else:
        raise SystemExit(f"unknown trial {name}")
