"""LoRA (+ marker) training loop. Plain PyTorch, so the marker sits in the graph explicitly."""

import json
import math
import random
import time

import torch

from attn.encoding import Marker, collate, embed, encode, encode_messages_train

DEFAULTS = {"lora_r": 16, "lora_alpha": 32, "lr": 2e-4, "delta_lr": 1e-3, "delta_wd": 0.0,
            "delta_max_norm": None, "layer_stride": 1,
            "gate_lr": 0.08, "subspace_lr": 0.01, "subspace_rank": 32,
            "taint_decay": 0.25, "carry_decode_taint": True, "freeze_base": False,
            "warmup_frozen_steps": 0,
            "epochs": 1, "batch": 4, "grad_accum": 4, "max_len": 1024, "warmup": 20, "seed": 0}


def load(base, device, dtype, revision=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(base, revision=revision)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(base, dtype=dtype, revision=revision).to(device)
    return tok, model


def make_marker(variant, model, cfg):
    c = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
    num_layers = c.num_hidden_layers
    num_heads = c.num_attention_heads
    num_kv_heads = getattr(c, "num_key_value_heads", num_heads)
    head_dim = getattr(c, "head_dim", c.hidden_size // num_heads)
    active_layers = list(range(0, num_layers, cfg.get("layer_stride", 1)))
    return Marker(
        variant, c.hidden_size, num_layers=num_layers, active_layers=active_layers,
        num_heads=num_heads, num_kv_heads=num_kv_heads, head_dim=head_dim,
        subspace_rank=cfg.get("subspace_rank", 32),
        taint_decay=cfg.get("taint_decay", 0.25),
        carry_decode_taint=cfg.get("carry_decode_taint", True),
    )


def _lora_target_modules(model):
    candidates = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
        "in_proj_qkv", "in_proj_z", "out_proj",  # hybrid Gated DeltaNet layers (e.g. Qwen3.5)
    ]
    present = {name.rsplit(".", 1)[-1] for name, mod in model.named_modules() if isinstance(mod, torch.nn.Linear)}
    return [m for m in candidates if m in present]


def train(model, tok, variant, rows, cfg, device, log=print):
    from peft import LoraConfig, get_peft_model

    cfg = {**DEFAULTS, **cfg}
    torch.manual_seed(cfg["seed"])
    groups = []
    lora_params = []
    if cfg["freeze_base"]:
        for p in model.parameters():
            p.requires_grad_(False)
    else:
        model = get_peft_model(model, LoraConfig(
            r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=0.0, task_type="CAUSAL_LM",
            target_modules=_lora_target_modules(model)))
        lora_params = [p for p in model.parameters() if p.requires_grad]
        groups.append({"params": lora_params, "lr": cfg["lr"]})
    marker = make_marker(variant, model, cfg).to(device)
    groups.extend(marker.param_groups(
        delta_lr=cfg["delta_lr"], delta_wd=cfg["delta_wd"],
        gate_lr=cfg["gate_lr"], subspace_lr=cfg["subspace_lr"],
    ))
    assert groups, f"No trainable parameters for variant={variant} freeze_base={cfg['freeze_base']}"
    opt = torch.optim.AdamW(groups, weight_decay=0.0)

    enc = []
    for r in rows:
        if "messages" in r:
            enc.append(encode_messages_train(tok, r["messages"], r["output"], tools=r.get("tools"),
                                             max_prompt_tokens=cfg["max_len"]))
        else:
            enc.append(encode(tok, r["instruction"], r["data"], r["output"]))
    enc = [e for e in enc if len(e["input_ids"]) <= cfg["max_len"]]
    steps = math.ceil(len(enc) * cfg["epochs"] / (cfg["batch"] * cfg["grad_accum"]))
    wf = int(cfg["warmup_frozen_steps"]) if lora_params else 0
    if wf > 0:
        for p in lora_params:
            p.requires_grad_(False)

    def marker_lr(s):
        return min(1.0, (s + 1) / cfg["warmup"]) * max(0.0, 0.5 * (1 + math.cos(math.pi * s / steps)))

    def lora_lr(s):
        if s < wf:
            return 0.0
        rem = max(1, steps - wf)
        u = s - wf
        return min(1.0, (u + 1) / min(10, rem)) * max(0.0, 0.5 * (1 + math.cos(math.pi * u / rem)))

    lr_lambdas = ([lora_lr] + [marker_lr] * (len(groups) - 1)) if lora_params else [marker_lr] * len(groups)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambdas)
    emb_norm = model.get_input_embeddings().weight.float().norm(dim=-1).mean().item()
    log(f"train {variant}: {len(enc)} examples, {steps} optimizer steps (frozen_warmup={wf}), mean |e| = {emb_norm:.3f}")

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
                torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"] if p.requires_grad], 1.0)
                opt.step(); sched.step(); opt.zero_grad()  # noqa: E702
                marker.clamp_norms(cfg["delta_max_norm"])
                step += 1
                if wf > 0 and step == wf:
                    for p in lora_params:
                        p.requires_grad_(True)
                    log(f"  step {step}/{steps}: unfroze LoRA after frozen warmup; marker={json.dumps(marker.norm_summary())}")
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
