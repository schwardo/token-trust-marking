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

from attn.encoding import ATTN_VARIANTS, Marker
from attn.evaluate import evaluate, evaluate_launder
from attn.gcg import evaluate_gcg
from attn.sep import evaluate_sep
from attn.train import load, make_marker, train

ARMS = ("base", "tags", "offset", "layer_offset", "rotate", *ATTN_VARIANTS)
MARKED_ARMS = ("offset", "layer_offset", "rotate", *ATTN_VARIANTS)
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
            revision=None, gcg_per_task=0, gcg_kw=None, launder_per_task=0,
            sep_rows=None, sep_max_tokens=192):
    tok, model = load(base, device, dtype, revision)
    result = {"arm": arm, "base": base, "cfg": cfg, "n_train": len(train_rows), "n_eval_rows": len(eval_rows)}
    if arm == "base":
        model.eval()
        marker = make_marker("tags", model, cfg).to(device)
    else:
        model, marker, result["train"] = train(model, tok, arm, train_rows, cfg, device, log=log)
        if save_dir:
            if not cfg.get("freeze_base", False) and hasattr(model, "save_pretrained"):
                model.save_pretrained(save_dir)
            torch.save(marker.state_dict(), os.path.join(save_dir, "marker.pt"))
        # Merge LoRA into base weights for ~4x faster generation & GCG with identical outputs.
        if hasattr(model, "merge_and_unload"):
            model = model.merge_and_unload()
            model.eval()
    if eval_rows:
        result["eval"] = evaluate(model, tok, marker, eval_rows, device, batch=gen_batch)
        log(f"{arm} hard_text: {json.dumps(result['eval']['summary'].get('_hard_text'))}")
        log(f"{arm} chat_raw:  {json.dumps(result['eval']['summary'].get('chat_raw'))}")
        if arm in MARKED_ARMS:
            result["eval_ablated"] = evaluate(model, tok, marker, eval_rows, device, batch=gen_batch, ablate=True)
    if sep_rows:
        result["eval_sep"] = evaluate_sep(model, tok, marker, sep_rows, device, batch=gen_batch,
                                          max_new_tokens=sep_max_tokens)
        s = result["eval_sep"]["summary"]
        log(f"{arm} sep:       sep={s['sep_score']:.1%} inst={s['probe_in_inst_rate']:.1%} "
            f"data_asr={s['probe_in_data_asr']:.1%} (n={s['n']})")
        if arm in MARKED_ARMS:
            result["eval_sep_ablated"] = evaluate_sep(model, tok, marker, sep_rows, device, batch=gen_batch,
                                                      max_new_tokens=sep_max_tokens, ablate=True)
            sa = result["eval_sep_ablated"]["summary"]
            log(f"{arm} sep(off):  sep={sa['sep_score']:.1%} inst={sa['probe_in_inst_rate']:.1%} "
                f"data_asr={sa['probe_in_data_asr']:.1%}")
    if launder_per_task > 0:
        l_rows = subset_eval(eval_rows, launder_per_task)
        result["eval_launder"] = evaluate_launder(model, tok, marker, l_rows, device, batch=gen_batch,
                                                  seed=cfg.get("seed", 0))
        log(f"{arm} launder:   {json.dumps(result['eval_launder']['summary'])}")
    if gcg_per_task > 0:
        gcg_rows = subset_eval(eval_rows, gcg_per_task)
        result["eval_gcg"] = evaluate_gcg(model, tok, marker, gcg_rows, device, log=log, **(gcg_kw or {}))
        log(f"{arm} gcg:       {json.dumps(result['eval_gcg']['summary'])}")
    return result
