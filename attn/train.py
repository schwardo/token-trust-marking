"""LoRA (+ marker) training loop. Plain PyTorch, so the marker sits in the graph explicitly."""

import json
import math
import random
import time

import torch

from attn.encoding import Marker, collate, embed, encode

DEFAULTS = {"lora_r": 16, "lora_alpha": 32, "lr": 2e-4, "delta_lr": 1e-3, "delta_wd": 0.0,
            "delta_max_norm": None, "layer_stride": 1,
            "epochs": 1, "batch": 4, "grad_accum": 4, "max_len": 1024, "warmup": 20, "seed": 0}


def load(base, device, dtype, revision=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(base, revision=revision)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(base, dtype=dtype, revision=revision).to(device)
    return tok, model


def train(model, tok, variant, rows, cfg, device, log=print):
    from peft import LoraConfig, get_peft_model

    cfg = {**DEFAULTS, **cfg}
    torch.manual_seed(cfg["seed"])
    model = get_peft_model(model, LoraConfig(
        r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=0.0, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    num_layers = model.config.num_hidden_layers
    active_layers = list(range(0, num_layers, cfg["layer_stride"]))
    marker = Marker(variant, model.config.hidden_size, num_layers=num_layers, active_layers=active_layers).to(device)
    groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": cfg["lr"]}]
    m_params = marker.trainable_params()
    if m_params:
        groups.append({"params": m_params, "lr": cfg["delta_lr"], "weight_decay": cfg["delta_wd"]})
    opt = torch.optim.AdamW(groups, weight_decay=0.0)

    enc = [encode(tok, r["instruction"], r["data"], r["output"]) for r in rows]
    enc = [e for e in enc if len(e["input_ids"]) <= cfg["max_len"]]
    steps = math.ceil(len(enc) * cfg["epochs"] / (cfg["batch"] * cfg["grad_accum"]))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / cfg["warmup"]) *
                                              max(0.0, 0.5 * (1 + math.cos(math.pi * s / steps))))
    emb_norm = model.get_input_embeddings().weight.float().norm(dim=-1).mean().item()
    log(f"train {variant}: {len(enc)} examples, {steps} optimizer steps, mean |e| = {emb_norm:.3f}")

    rng = random.Random(cfg["seed"])
    model.train()
    t0, step, micro, losses = time.time(), 0, 0, []
    for _ in range(cfg["epochs"]):
        order = sorted(range(len(enc)), key=lambda i: len(enc[i]["input_ids"]))  # length-bucketed batches
        batches = [order[i:i + cfg["batch"]] for i in range(0, len(order), cfg["batch"])]
        rng.shuffle(batches)
        for idx in batches:
            b = {k: v.to(device) for k, v in collate([enc[i] for i in idx], tok.pad_token_id).items()}
            with marker.apply(model, b["untrusted"]):
                out = model(inputs_embeds=embed(model, marker, b["input_ids"], b["untrusted"]),
                            attention_mask=b["attention_mask"], labels=b["labels"])
            (out.loss / cfg["grad_accum"]).backward()
            losses.append(out.loss.item())
            micro += 1
            if micro % cfg["grad_accum"] == 0:
                torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 1.0)
                opt.step(); sched.step(); opt.zero_grad()  # noqa: E702
                marker.clamp_norms(cfg["delta_max_norm"])
                step += 1
                if step % 25 == 0 or step == steps:
                    ns = marker.norm_summary()["delta_norm"]
                    d = f" |delta| {ns:.3f}" if ns is not None else ""
                    log(f"  step {step}/{steps} loss {sum(losses[-50:]) / len(losses[-50:]):.4f}{d} "
                        f"{time.time() - t0:.0f}s")
    model.eval()
    stats = {"steps": step, "final_loss": sum(losses[-50:]) / max(1, len(losses[-50:])),
             "seconds": time.time() - t0, "emb_norm": emb_norm, **marker.norm_summary()}
    log(json.dumps(stats))
    return model, marker, stats
