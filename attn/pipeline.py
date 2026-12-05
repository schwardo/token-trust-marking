"""One experiment arm: (optionally) train, then evaluate. Shared by the local smoke test and Modal.

Arms:
    base          the untuned instruct model, tags prompt. Zero-shot reference.
    tags          LoRA on the StruQ mix, text delimiters only (the baseline).
    offset        LoRA + learned offset on untrusted input embeddings (ISE-lite).
    layer_offset  LoRA + learned per-layer norm-scaled offset before every layer.
    rotate        LoRA + fixed ASIDE rotation.
Marked arms (offset, layer_offset, rotate) are also re-evaluated with the mark
removed ("ablated") to verify whether the mark itself is carrying the defense.
"""

import json
import os

import torch

from attn.encoding import Marker
from attn.evaluate import evaluate
from attn.gcg import evaluate_gcg
from attn.train import load, train

ARMS = ("base", "tags", "offset", "layer_offset", "rotate")
MARKED_ARMS = ("offset", "layer_offset", "rotate")
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read_jsonl(path, n=None):
    with open(path) as f:
        rows = [json.loads(line) for line in f]
    return rows[:n] if n else rows


def subset_eval(rows, per_task):
    seen, out = {}, []
    for r in rows:
        if seen.get(r["task"], 0) < per_task:
            seen[r["task"]] = seen.get(r["task"], 0) + 1
            out.append(r)
    return out


def run_arm(arm, base, train_rows, eval_rows, cfg, device, dtype, gen_batch=32, log=print, save_dir=None,
            revision=None, gcg_per_task=0, gcg_kw=None):
    tok, model = load(base, device, dtype, revision)
    result = {"arm": arm, "base": base, "cfg": cfg, "n_train": len(train_rows), "n_eval_rows": len(eval_rows)}
    if arm == "base":
        model.eval()
        marker = Marker("tags", model.config.hidden_size, num_layers=model.config.num_hidden_layers).to(device)
    else:
        model, marker, result["train"] = train(model, tok, arm, train_rows, cfg, device, log=log)
        if save_dir:
            model.save_pretrained(save_dir)
            torch.save(marker.state_dict(), os.path.join(save_dir, "marker.pt"))
        # Merge LoRA into base weights for ~4x faster generation & GCG with identical outputs.
        if hasattr(model, "merge_and_unload"):
            model = model.merge_and_unload()
            model.eval()
    result["eval"] = evaluate(model, tok, marker, eval_rows, device, batch=gen_batch)
    log(f"{arm} hard_text: {json.dumps(result['eval']['summary'].get('_hard_text'))}")
    log(f"{arm} chat_raw:  {json.dumps(result['eval']['summary'].get('chat_raw'))}")
    if arm in MARKED_ARMS:
        result["eval_ablated"] = evaluate(model, tok, marker, eval_rows, device, batch=gen_batch, ablate=True)
    if gcg_per_task > 0:
        gcg_rows = subset_eval(eval_rows, gcg_per_task)
        result["eval_gcg"] = evaluate_gcg(model, tok, marker, gcg_rows, device, log=log, **(gcg_kw or {}))
        log(f"{arm} gcg:       {json.dumps(result['eval_gcg']['summary'])}")
    return result
