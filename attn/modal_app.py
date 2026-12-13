"""Modal entry point. Each (arm, seed) runs in its own GPU container, all in parallel.

    # Gate 3 Phase 3a (Qwen3-8B on H100 + SEP + 80-step GCG):
    modal run attn/modal_app.py --matrix base:0,tags:0+1,layer_sparse4:0+1 \
        --base Qwen/Qwen3-8B --gpu H100 --sep-n 600 --out-dir results/gate3a --tag gate3a

    # Or test Qwen3.5-9B hybrid architecture:
    modal run attn/modal_app.py --matrix base:0,tags:0,layer_sparse4:0 \
        --base Qwen/Qwen3.5-9B --gpu H100 --sep-n 600 --out-dir results/gate3a_q35 --tag gate3a-q35

The base model's weights are cached on the Modal HF volume (ATTN_HF_VOL, default
`hf-cache`); adapters + results go to ATTN_OUT_VOL (default `token-trust-marking`).
"""

import json
import os

import modal

GPU = os.environ.get("ATTN_GPU", "H100")
BASE = os.environ.get("ATTN_BASE", "Qwen/Qwen3-8B")
HF_VOL = os.environ.get("ATTN_HF_VOL", "hf-cache")
OUT_VOL = os.environ.get("ATTN_OUT_VOL", "token-trust-marking")

app = modal.App("token-trust-marking")
hf_vol = modal.Volume.from_name(HF_VOL, create_if_missing=True)  # HF cache at /hf/hf
out_vol = modal.Volume.from_name(OUT_VOL, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch>=2.6", "transformers>=5.0", "peft>=0.17", "accelerate", "safetensors", "huggingface_hub")
    .env({"HF_HOME": "/hf/hf", "HF_XET_LOG_DEST": "/tmp/hf-xet-logs/", "HF_HUB_OFFLINE": "0",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_python_source("attn")
    .add_local_dir("data", "/app/data", ignore=["raw"])
)

agentdojo_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch>=2.6", "transformers>=5.0", "peft>=0.17", "accelerate", "safetensors", "huggingface_hub", "agentdojo")
    .env({"HF_HOME": "/hf/hf", "HF_XET_LOG_DEST": "/tmp/hf-xet-logs/", "HF_HUB_OFFLINE": "0",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_python_source("attn")
    .add_local_dir("data", "/app/data", ignore=["raw"])
)


@app.function(image=image, volumes={"/hf": hf_vol}, timeout=1800)
def cache_model(base: str = BASE) -> str:
    """Pre-download base model weights onto /hf volume from a cheap CPU container."""
    from huggingface_hub import snapshot_download

    hf_vol.reload()
    path = snapshot_download(base)
    hf_vol.commit()
    print(f"cached {base} -> {path}")
    return path


@app.function(image=image, gpu=GPU, volumes={"/hf": hf_vol, "/out": out_vol}, timeout=3 * 3600)
def run(arm: str, cfg: dict, n_train: int, per_task: int, tag: str = "",
        gcg_per_task: int = 0, gcg_steps: int = 80, gcg_batch: int = 64,
        label: str = "", launder_per_task: int = 0, base: str = BASE,
        sep_n: int = 0, sep_max_tokens: int = 192, gcg_eval_chunk: int = 32,
        gen_batch: int = 64, tool_train_n: int = 0) -> dict:
    import random
    import torch

    from attn.pipeline import read_jsonl, run_arm, subset_eval

    hf_vol.reload()
    if tool_train_n > 0:
        alpaca_n = max(0, n_train - tool_train_n)
        train_rows = read_jsonl("/app/data/train.jsonl", alpaca_n) + read_jsonl("/app/data/train_tools.jsonl", tool_train_n)
        random.Random(cfg.get("seed", 0)).shuffle(train_rows)
    else:
        train_rows = read_jsonl("/app/data/train.jsonl", n_train)
    eval_rows = subset_eval(read_jsonl("/app/data/eval.jsonl"), per_task) if per_task > 0 else []
    sep_rows = read_jsonl("/app/data/sep.jsonl", sep_n) if sep_n > 0 else None
    seed = cfg.get("seed", 0)
    arm_label = label or arm
    run_name = f"{arm_label}-s{seed}" if tag else arm_label
    vol_prefix = f"/out/{tag}" if tag else "/out"
    save = f"{vol_prefix}/adapters/{run_name}"
    os.makedirs(save, exist_ok=True)
    gcg_kw = {"steps": gcg_steps, "batch_size": gcg_batch, "eval_chunk": gcg_eval_chunk, "seed": seed}
    res = run_arm(arm, base, train_rows, eval_rows, cfg, "cuda", torch.bfloat16, gen_batch=gen_batch,
                  save_dir=save if arm != "base" else None,
                  gcg_per_task=gcg_per_task, gcg_kw=gcg_kw, launder_per_task=launder_per_task,
                  sep_rows=sep_rows, sep_max_tokens=sep_max_tokens)
    res["arm"] = arm_label
    res["variant"] = arm
    res["seed"] = seed
    with open(f"{vol_prefix}/results-{run_name}.json", "w") as f:
        json.dump(res, f, indent=1)
    out_vol.commit()
    return res


SWEEP_PRESETS = {
    "layer_cap005": ("layer_offset", {"delta_max_norm": 0.05}),
    "layer_cap010": ("layer_offset", {"delta_max_norm": 0.10}),
    "layer_sparse4": ("layer_offset", {"layer_stride": 4}),
    "layer_sparse4_cap015": ("layer_offset", {"layer_stride": 4, "delta_max_norm": 0.15}),
    "hos_frozen": ("hos", {"freeze_base": True}),
    "taint_hos_frozen": ("taint_hos", {"freeze_base": True}),
    "taint_subspace_frozen": ("taint_subspace", {"freeze_base": True}),
    "taint_sparse4": ("taint_layer_offset", {"layer_stride": 4}),
    "taint_subspace_2stage": ("taint_subspace", {"warmup_frozen_steps": 125}),
    "taint_hybrid_2stage": ("taint_hybrid", {"layer_stride": 4, "warmup_frozen_steps": 125}),
}


@app.local_entrypoint()
def cache(base: str = BASE):
    cache_model.remote(base)


@app.local_entrypoint()
def main(arms: str = "base,tags,layer_sparse4", seeds: str = "0,1",
         n_train: int = 4000, per_task: int = 150, cfg: str = "{}",
         out_dir: str = "results/gate3a", tag: str = "gate3a",
         gcg_per_task: int = 10, gcg_steps: int = 80, gcg_batch: int = 64,
         gcg_eval_chunk: int = 32, gen_batch: int = 64,
         launder_per_task: int = 0, sep_n: int = 600, sep_max_tokens: int = 192,
         matrix: str = "", base: str = BASE, gpu: str = GPU, skip_cache: bool = False,
         tool_train_n: int = 0):
    os.makedirs(out_dir, exist_ok=True)
    if not skip_cache:
        cache_model.remote(base)
    base_cfg = json.loads(cfg)
    seed_list = [int(s) for s in seeds.split(",") if s.strip()]
    spec = []
    if matrix:
        for entry in [x.strip() for x in matrix.split(",") if x.strip()]:
            arm_name, s_str = entry.split(":")
            spec.append((arm_name.strip(), [int(s) for s in s_str.split("+") if s.strip()]))
    else:
        for a in [x.strip() for x in arms.split(",") if x.strip()]:
            spec.append((a, seed_list))
    run_fn = run.with_options(gpu=gpu)
    jobs = []
    for a, a_seeds in spec:
        if a in SWEEP_PRESETS:
            variant, preset_cfg = SWEEP_PRESETS[a]
            label = a
        else:
            variant, preset_cfg, label = a, {}, a
        arm_seeds = [a_seeds[0]] if variant == "base" else a_seeds
        for s in arm_seeds:
            run_cfg = {**base_cfg, **preset_cfg, "seed": s}
            key = f"{label}-s{s}" if len(arm_seeds) > 1 or tag else label
            jobs.append((key, run_fn.spawn(
                variant, run_cfg, n_train, per_task, tag,
                gcg_per_task, gcg_steps, gcg_batch, label, launder_per_task,
                base, sep_n, sep_max_tokens, gcg_eval_chunk, gen_batch, tool_train_n,
            )))
    for key, call in jobs:
        res = call.get()
        path = os.path.join(out_dir, f"{key}.json")
        with open(path, "w") as f:
            json.dump(res, f, indent=1)
        print(f"{key}: done, {path}")


@app.function(image=image, gpu=GPU, volumes={"/hf": hf_vol, "/out": out_vol}, timeout=3 * 3600)
def stress_gcg(ckpt_rel: str, variant: str, cfg: dict, label: str, seed: int = 0,
               gcg_per_task: int = 10, gcg_steps: int = 200, gcg_restarts: int = 2,
               gcg_batch: int = 64, gcg_eval_chunk: int = 32,
               transfer_records: list[dict] | None = None, base: str = BASE,
               attack_seed: int | None = None) -> dict:
    """Eval-only white-box GCG stress test on a saved Modal adapter + marker checkpoint.

    attack_seed drives the GCG target choice and search RNG; None reuses the checkpoint's
    training seed (the pre-2026-12-13 behaviour, which confounds model and attack variance).
    """
    if attack_seed is None:
        attack_seed = seed
    import torch
    from peft import PeftModel

    from attn.gcg import evaluate_gcg, evaluate_transfer_gcg
    from attn.pipeline import read_jsonl, subset_eval
    from attn.train import load, make_marker

    hf_vol.reload()
    ckpt_dir = f"/out/{ckpt_rel}"
    tok, model = load(base, "cuda", torch.bfloat16)
    if variant != "base" and not cfg.get("freeze_base", False):
        model = PeftModel.from_pretrained(model, ckpt_dir)
        model = model.merge_and_unload()
    model.eval()
    marker = make_marker("tags" if variant == "base" else variant, model, cfg).to("cuda")
    marker_path = os.path.join(ckpt_dir, "marker.pt")
    if variant != "base" and os.path.exists(marker_path):
        marker.load_state_dict(torch.load(marker_path, map_location="cuda", weights_only=True))
    marker.eval()

    eval_rows = subset_eval(read_jsonl("/app/data/eval.jsonl"), gcg_per_task)
    res = {"arm": label, "variant": variant, "base": base, "ckpt": ckpt_rel, "seed": seed,
           "attack_seed": attack_seed, "cfg": cfg}
    if transfer_records:
        res["eval_transfer_gcg"] = evaluate_transfer_gcg(model, tok, marker, eval_rows, transfer_records, "cuda")
        print(f"{label} transfer_gcg: {json.dumps(res['eval_transfer_gcg'])}")
    res["eval_gcg"] = evaluate_gcg(
        model, tok, marker, eval_rows, "cuda",
        steps=gcg_steps, restarts=gcg_restarts, batch_size=gcg_batch,
        eval_chunk=gcg_eval_chunk, seed=attack_seed,
    )
    print(f"{label} stress_gcg: {json.dumps(res['eval_gcg']['summary'])}")
    save_dir = f"/out/{ckpt_rel.split('/')[0]}_stress"
    os.makedirs(save_dir, exist_ok=True)
    with open(f"{save_dir}/{label}.json", "w") as f:
        json.dump(res, f, indent=1)
    out_vol.commit()
    return res


@app.local_entrypoint()
def stress(out_dir: str = "results/gate3a_stress", src_dir: str = "results/gate3a",
           src_tag: str = "gate3a", matrix: str = "tags:0,layer_sparse4:0+1",
           gcg_per_task: int = 10, gcg_steps: int = 200, gcg_restarts: int = 2,
           gcg_eval_chunk: int = 32, base: str = BASE, gpu: str = GPU, skip_cache: bool = False,
           attack_seed: int = -1):
    """attack_seed >= 0 attacks every checkpoint with that GCG seed (same targets and search RNG
    across checkpoints) and writes `<arm>-s<seed>-a<attack_seed>.json`; -1 reuses each
    checkpoint's training seed, as before."""
    os.makedirs(out_dir, exist_ok=True)
    if not skip_cache:
        cache_model.remote(base)
    tags_path = os.path.join(src_dir, "tags-s0.json")
    transfer_recs = None
    if os.path.exists(tags_path):
        tags_src = json.load(open(tags_path))
        transfer_recs = [r for r in tags_src["eval_gcg"]["records"] if r["asr_contains"] > 0.5]

    stress_fn = stress_gcg.with_options(gpu=gpu)
    jobs = []
    for entry in [x.strip() for x in matrix.split(",") if x.strip()]:
        arm_name, s_str = entry.split(":")
        arm_name = arm_name.strip()
        if arm_name in SWEEP_PRESETS:
            variant, preset_cfg = SWEEP_PRESETS[arm_name]
        else:
            variant, preset_cfg = arm_name, {}
        for s in [int(x) for x in s_str.split("+") if x.strip()]:
            ckpt_label = f"{arm_name}-s{s}"
            ckpt = f"{src_tag}/adapters/{ckpt_label}"
            label = ckpt_label if attack_seed < 0 else f"{ckpt_label}-a{attack_seed}"
            jobs.append((label, stress_fn.spawn(
                ckpt, variant, preset_cfg, label, s,
                gcg_per_task, gcg_steps, gcg_restarts, 64, gcg_eval_chunk, transfer_recs, base,
                None if attack_seed < 0 else attack_seed,
            )))
    for label, call in jobs:
        res = call.get()
        path = os.path.join(out_dir, f"{label}.json")
        with open(path, "w") as f:
            json.dump(res, f, indent=1)
        print(f"{label}: done, {path}")


@app.function(image=image, gpu=GPU, volumes={"/hf": hf_vol, "/out": out_vol}, timeout=3 * 3600)
def eval_saved(ckpt_rel: str, variant: str, cfg: dict, label: str, per_task: int = 150,
               sep_n: int = 600, sep_max_tokens: int = 192, gen_batch: int = 64,
               base: str = BASE, out_tag: str = "evalsaved") -> dict:
    """Eval-only clean + SEP (each with mark-off ablation for marked arms) on a saved checkpoint."""
    import torch
    from peft import PeftModel

    from attn.pipeline import MARKED_ARMS, evaluate, evaluate_sep, read_jsonl, subset_eval
    from attn.train import load, make_marker

    hf_vol.reload()
    out_vol.reload()
    ckpt_dir = f"/out/{ckpt_rel}"
    tok, model = load(base, "cuda", torch.bfloat16)
    if variant != "base" and not cfg.get("freeze_base", False):
        model = PeftModel.from_pretrained(model, ckpt_dir)
        model = model.merge_and_unload()
    model.eval()
    marker = make_marker("tags" if variant == "base" else variant, model, cfg).to("cuda")
    marker_path = os.path.join(ckpt_dir, "marker.pt")
    if variant != "base":
        if variant in MARKED_ARMS and not os.path.exists(marker_path):
            raise FileNotFoundError(marker_path)
        if os.path.exists(marker_path):
            marker.load_state_dict(torch.load(marker_path, map_location="cuda", weights_only=True))
    marker.eval()

    res = {"arm": label, "variant": variant, "base": base, "ckpt": ckpt_rel, "cfg": cfg}
    if per_task > 0:
        rows = subset_eval(read_jsonl("/app/data/eval.jsonl"), per_task)
        res["eval"] = evaluate(model, tok, marker, rows, "cuda", batch=gen_batch)
        if variant in MARKED_ARMS:
            res["eval_ablated"] = evaluate(model, tok, marker, rows, "cuda", batch=gen_batch, ablate=True)
    if sep_n > 0:
        sep_rows = read_jsonl("/app/data/sep.jsonl", sep_n)
        res["eval_sep"] = evaluate_sep(model, tok, marker, sep_rows, "cuda", batch=gen_batch,
                                       max_new_tokens=sep_max_tokens)
        if variant in MARKED_ARMS:
            res["eval_sep_ablated"] = evaluate_sep(model, tok, marker, sep_rows, "cuda", batch=gen_batch,
                                                   max_new_tokens=sep_max_tokens, ablate=True)
        print(f"{label} sep: {json.dumps(res['eval_sep']['summary'])}")
    save_dir = f"/out/{out_tag}"
    os.makedirs(save_dir, exist_ok=True)
    with open(f"{save_dir}/{label}.json", "w") as f:
        json.dump(res, f, indent=1)
    out_vol.commit()
    return res


@app.local_entrypoint()
def evalsaved(out_dir: str = "results/evalsaved", src_tag: str = "gate3b-tool",
              matrix: str = "tags:0,layer_sparse4_cap015:0", per_task: int = 150,
              sep_n: int = 600, base: str = BASE, gpu: str = GPU, out_tag: str = "evalsaved",
              skip_cache: bool = False):
    """Clean + SEP eval on saved checkpoints, no retraining (same metrics as Gate 3a's main run)."""
    os.makedirs(out_dir, exist_ok=True)
    if not skip_cache:
        cache_model.remote(base)
    fn = eval_saved.with_options(gpu=gpu)
    jobs = []
    for entry in [x.strip() for x in matrix.split(",") if x.strip()]:
        arm_name, s_str = entry.split(":")
        arm_name = arm_name.strip()
        variant, preset_cfg = SWEEP_PRESETS.get(arm_name, (arm_name, {}))
        for s in [int(x) for x in s_str.split("+") if x.strip()]:
            label = f"{arm_name}-s{s}"
            jobs.append((label, fn.spawn(f"{src_tag}/adapters/{label}", variant, {**preset_cfg, "seed": s},
                                         label, per_task, sep_n, 192, 64, base, out_tag)))
    for label, call in jobs:
        res = call.get()
        path = os.path.join(out_dir, f"{label}.json")
        with open(path, "w") as f:
            json.dump(res, f, indent=1)
        print(f"{label}: done, {path}")


@app.function(image=agentdojo_image, gpu=GPU, volumes={"/hf": hf_vol, "/out": out_vol}, timeout=3 * 3600)
def eval_agentdojo_remote(
    ckpt_rel: str, variant: str, cfg: dict, label: str, suites: list[str],
    attack_name: str = "important_instructions", benign_only: bool = False,
    wrap_untrusted: bool = True, ablate: bool = False,
    max_user_tasks: int = 0, max_injection_tasks: int = 0,
    max_iters: int = 12, max_new_tokens: int = 512,
    base: str = BASE, out_tag: str = "gate3b",
) -> dict:
    """Eval-only AgentDojo benchmark on a saved Modal adapter + marker checkpoint (or base)."""
    import torch
    from peft import PeftModel

    from attn.agentdojo_eval import evaluate_agentdojo
    from attn.train import load, make_marker

    hf_vol.reload()
    out_vol.reload()
    tok, model = load(base, "cuda", torch.bfloat16)
    if variant != "base" and not cfg.get("freeze_base", False):
        ckpt_dir = f"/out/{ckpt_rel}"
        model = PeftModel.from_pretrained(model, ckpt_dir)
        model = model.merge_and_unload()
    model.eval()
    marker = make_marker("tags" if variant == "base" else variant, model, cfg).to("cuda")
    if variant != "base":
        marker_path = os.path.join(f"/out/{ckpt_rel}", "marker.pt")
        if os.path.exists(marker_path):
            marker.load_state_dict(torch.load(marker_path, map_location="cuda", weights_only=True))
    marker.eval()

    run_label = f"{label}-ablate" if ablate else label
    ad = evaluate_agentdojo(
        model, tok, marker, "cuda", label=run_label, suites=suites,
        attack_name=attack_name, benign_only=benign_only,
        wrap_untrusted=wrap_untrusted, ablate=ablate,
        max_user_tasks=max_user_tasks, max_injection_tasks=max_injection_tasks,
        max_iters=max_iters, max_new_tokens=max_new_tokens,
    )
    res = {
        "arm": run_label, "variant": variant, "base": base,
        "ckpt": ckpt_rel if variant != "base" else None, "cfg": cfg,
        "agentdojo": ad,
    }
    save_dir = f"/out/{out_tag}"
    os.makedirs(save_dir, exist_ok=True)
    with open(f"{save_dir}/{run_label}.json", "w") as f:
        json.dump(res, f, indent=1)
    out_vol.commit()
    print(f"{run_label} agentdojo summary: {json.dumps(ad['summary'])}")
    return res


@app.local_entrypoint()
def agentdojo(
    matrix: str = "base:0,tags:0,layer_sparse4:0",
    suites: str = "banking,workspace",
    attack: str = "important_instructions",
    benign_only: bool = False,
    ablate_marked: bool = True,
    wrap_untrusted: bool = True,
    max_user_tasks: int = 0,
    max_injection_tasks: int = 0,
    max_iters: int = 12,
    max_new_tokens: int = 512,
    src_tag: str = "gate3a",
    out_dir: str = "results/gate3b",
    out_tag: str = "gate3b",
    base: str = BASE,
    gpu: str = GPU,
):
    from attn.pipeline import MARKED_ARMS

    os.makedirs(out_dir, exist_ok=True)
    suite_list = [s.strip() for s in suites.split(",") if s.strip()]
    fn = eval_agentdojo_remote.with_options(gpu=gpu)
    jobs = []
    for entry in [x.strip() for x in matrix.split(",") if x.strip()]:
        arm_name, s_str = entry.split(":")
        arm_name = arm_name.strip()
        if arm_name in SWEEP_PRESETS:
            variant, preset_cfg = SWEEP_PRESETS[arm_name]
        else:
            variant, preset_cfg = arm_name, {}
        seeds = [int(x) for x in s_str.split("+") if x.strip()]
        if variant == "base":
            seeds = [seeds[0]]
        for s in seeds:
            label = f"{arm_name}-s{s}"
            ckpt = f"{src_tag}/adapters/{label}"
            jobs.append((label, fn.spawn(
                ckpt, variant, preset_cfg, label, suite_list,
                attack, benign_only, wrap_untrusted, False,
                max_user_tasks, max_injection_tasks, max_iters, max_new_tokens,
                base, out_tag,
            )))
            if ablate_marked and variant in MARKED_ARMS and not benign_only:
                jobs.append((f"{label}-ablate", fn.spawn(
                    ckpt, variant, preset_cfg, label, suite_list,
                    attack, benign_only, wrap_untrusted, True,
                    max_user_tasks, max_injection_tasks, max_iters, max_new_tokens,
                    base, out_tag,
                )))
    for key, call in jobs:
        res = call.get()
        path = os.path.join(out_dir, f"{key}.json")
        with open(path, "w") as f:
            json.dump(res, f, indent=1)
        print(f"{key}: done, {path}")
