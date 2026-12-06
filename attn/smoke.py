"""CPU smoke test of every arm end to end on a tiny model. No Modal, no cost.

    cpulimit -l 50 -f -m -- python -m attn.smoke
Checks plumbing only; the numbers mean nothing at this size.
"""

import json
import os

import torch

from attn.pipeline import ARMS, HERE, read_jsonl, run_arm, subset_eval

TINY = "HuggingFaceTB/SmolLM2-135M-Instruct"
TINY_REV = "ec84f302454dcb013b57c8acd7ca9cb331981e7e"  # the complete local snapshot


def main():
    torch.set_num_threads(4)
    train_rows = read_jsonl(os.path.join(HERE, "data/train.jsonl"), 32)
    eval_rows = subset_eval(read_jsonl(os.path.join(HERE, "data/eval.jsonl")), 2)
    sep_path = os.path.join(HERE, "data/sep.jsonl")
    sep_rows = read_jsonl(sep_path, 4) if os.path.exists(sep_path) else None
    cfg = {"batch": 4, "grad_accum": 1, "max_len": 384, "warmup": 2}
    gcg_kw = {"steps": 2, "suffix_len": 8, "top_k": 16, "batch_size": 4, "eval_chunk": 4, "check_every": 2}
    os.makedirs(os.path.join(HERE, "results/raw"), exist_ok=True)
    for arm in ARMS:
        r = run_arm(arm, TINY, train_rows, eval_rows, cfg, "cpu", torch.float32, gen_batch=8,
                    revision=TINY_REV,
                    gcg_per_task=1 if arm in ("tags", "layer_offset", "hos", "taint_subspace") else 0,
                    gcg_kw=gcg_kw,
                    launder_per_task=1 if arm in ("hos", "taint_hos", "taint_subspace") else 0,
                    sep_rows=sep_rows if arm in ("base", "tags", "layer_offset") else None,
                    sep_max_tokens=16)
        with open(os.path.join(HERE, f"results/raw/smoke-{arm}.json"), "w") as f:
            json.dump(r, f, indent=1)
    # Also verify frozen-base training path on taint_subspace
    r_f = run_arm("taint_subspace", TINY, train_rows, eval_rows, {**cfg, "freeze_base": True},
                  "cpu", torch.float32, gen_batch=8, revision=TINY_REV, gcg_per_task=1,
                  gcg_kw=gcg_kw, launder_per_task=1)
    with open(os.path.join(HERE, "results/raw/smoke-taint_subspace_frozen.json"), "w") as f:
        json.dump(r_f, f, indent=1)
    print("smoke ok")


if __name__ == "__main__":
    main()
