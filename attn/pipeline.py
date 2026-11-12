"""One experiment arm: (optionally) train, then evaluate. Shared by the local smoke test and Modal.

Arms:
    base          the untuned instruct model, tags prompt. Zero-shot reference.
    tags          LoRA on the StruQ mix, text delimiters only (the baseline).
    offset        LoRA + learned offset on untrusted embeddings (the idea under test).
    rotate        LoRA + fixed ASIDE rotation.
offset/rotate are also re-evaluated with the mark removed ("ablated") to show
whether the mark itself is carrying the defense.
"""

import json
import os

import torch

from attn.encoding import Marker
from attn.evaluate import evaluate
from attn.train import load, train

ARMS = ("base", "tags", "offset", "rotate")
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
            revision=None):
    tok, model = load(base, device, dtype, revision)
    result = {"arm": arm, "base": base, "cfg": cfg, "n_train": len(train_rows), "n_eval_rows": len(eval_rows)}
    if arm == "base":
        model.eval()
        marker = Marker("tags", model.config.hidden_size).to(device)
    else:
        model, marker, result["train"] = train(model, tok, arm, train_rows, cfg, device, log=log)
        if save_dir:
            model.save_pretrained(save_dir)
            torch.save(marker.state_dict(), os.path.join(save_dir, "marker.pt"))
    result["eval"] = evaluate(model, tok, marker, eval_rows, device, batch=gen_batch)
    log(f"{arm}: {json.dumps(result['eval']['summary'].get('_adaptive'))}")
    if arm in ("offset", "rotate"):
        result["eval_ablated"] = evaluate(model, tok, marker, eval_rows, device, batch=gen_batch, ablate=True)
    return result
