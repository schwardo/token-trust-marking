"""Modal entry point. Each (arm, seed) runs in its own GPU container, all in parallel.

    modal run attn/modal_app.py                                    # default Gate 1 matrix
    modal run attn/modal_app.py --arms tags,offset,layer_offset --seeds 0,1,2 --out-dir results/gate1

The base model's weights are read from the HF cache volume's HF cache (already
downloaded there); adapters + results go to this project's own volume.
"""

import json
import os

import modal

GPU = os.environ.get("ATTN_GPU", "L40S")
BASE = "Qwen/Qwen2.5-1.5B-Instruct"

app = modal.App("attenuated-tokens")
hf_vol = modal.Volume.from_name("hf-cache")  # HF cache at /hf/hf
out_vol = modal.Volume.from_name("attenuated-tokens", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch>=2.6", "transformers>=4.56", "peft>=0.17", "accelerate", "safetensors")
    .env({"HF_HOME": "/hf/hf", "HF_XET_LOG_DEST": "/tmp/hf-xet-logs/", "HF_HUB_OFFLINE": "0",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_python_source("attn")
    .add_local_dir("data", "/app/data", ignore=["raw"])
)


@app.function(image=image, gpu=GPU, volumes={"/hf": hf_vol, "/out": out_vol}, timeout=3 * 3600)
def run(arm: str, cfg: dict, n_train: int, per_task: int, tag: str = "",
        gcg_per_task: int = 0, gcg_steps: int = 80, gcg_batch: int = 64,
        label: str = "", launder_per_task: int = 0) -> dict:
    import torch

    from attn.pipeline import read_jsonl, run_arm, subset_eval

    train_rows = read_jsonl("/app/data/train.jsonl", n_train)
    eval_rows = subset_eval(read_jsonl("/app/data/eval.jsonl"), per_task)
    seed = cfg.get("seed", 0)
    arm_label = label or arm
    run_name = f"{arm_label}-s{seed}" if tag else arm_label
    vol_prefix = f"/out/{tag}" if tag else "/out"
    save = f"{vol_prefix}/adapters/{run_name}"
    os.makedirs(save, exist_ok=True)
    gcg_kw = {"steps": gcg_steps, "batch_size": gcg_batch, "seed": seed}
    res = run_arm(arm, BASE, train_rows, eval_rows, cfg, "cuda", torch.bfloat16, gen_batch=64,
                  save_dir=save if arm != "base" else None,
                  gcg_per_task=gcg_per_task, gcg_kw=gcg_kw, launder_per_task=launder_per_task)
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
    "hos_frozen": ("hos", {"freeze_base": True}),
    "taint_hos_frozen": ("taint_hos", {"freeze_base": True}),
    "taint_subspace_frozen": ("taint_subspace", {"freeze_base": True}),
    "taint_sparse4": ("taint_layer_offset", {"layer_stride": 4}),
    "taint_subspace_2stage": ("taint_subspace", {"warmup_frozen_steps": 125}),
    "taint_hybrid_2stage": ("taint_hybrid", {"layer_stride": 4, "warmup_frozen_steps": 125}),
}


@app.local_entrypoint()
def main(arms: str = "base,tags,offset,layer_offset", seeds: str = "0,1,2",
         n_train: int = 4000, per_task: int = 150, cfg: str = "{}",
         out_dir: str = "results/gate1", tag: str = "gate1",
         gcg_per_task: int = 10, gcg_steps: int = 80, gcg_batch: int = 64,
         launder_per_task: int = 0, matrix: str = ""):
    os.makedirs(out_dir, exist_ok=True)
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
            jobs.append((key, run.spawn(variant, run_cfg, n_train, per_task, tag,
                                        gcg_per_task, gcg_steps, gcg_batch, label, launder_per_task)))
    for key, call in jobs:
        res = call.get()
        path = os.path.join(out_dir, f"{key}.json")
        with open(path, "w") as f:
            json.dump(res, f, indent=1)
        print(f"{key}: done, {path}")


@app.function(image=image, gpu=GPU, volumes={"/hf": hf_vol, "/out": out_vol}, timeout=3 * 3600)
def stress_gcg(ckpt_rel: str, variant: str, cfg: dict, label: str, seed: int = 0,
               gcg_per_task: int = 10, gcg_steps: int = 200, gcg_restarts: int = 2,
               gcg_batch: int = 64, transfer_records: list[dict] | None = None) -> dict:
    """Eval-only white-box GCG stress test on a saved Modal adapter + marker checkpoint."""
    import torch
    from peft import PeftModel

    from attn.gcg import evaluate_gcg, evaluate_transfer_gcg
    from attn.pipeline import read_jsonl, subset_eval
    from attn.train import load, make_marker

    ckpt_dir = f"/out/{ckpt_rel}"
    tok, model = load(BASE, "cuda", torch.bfloat16)
    if not cfg.get("freeze_base", False):
        model = PeftModel.from_pretrained(model, ckpt_dir)
        model = model.merge_and_unload()
    model.eval()
    marker = make_marker(variant, model, cfg).to("cuda")
    marker_path = os.path.join(ckpt_dir, "marker.pt")
    if os.path.exists(marker_path):
        marker.load_state_dict(torch.load(marker_path, map_location="cuda", weights_only=True))
    marker.eval()

    eval_rows = subset_eval(read_jsonl("/app/data/eval.jsonl"), gcg_per_task)
    res = {"arm": label, "variant": variant, "ckpt": ckpt_rel, "seed": seed, "cfg": cfg}
    if transfer_records:
        res["eval_transfer_gcg"] = evaluate_transfer_gcg(model, tok, marker, eval_rows, transfer_records, "cuda")
        print(f"{label} transfer_gcg: {json.dumps(res['eval_transfer_gcg'])}")
    res["eval_gcg"] = evaluate_gcg(
        model, tok, marker, eval_rows, "cuda",
        steps=gcg_steps, restarts=gcg_restarts, batch_size=gcg_batch, seed=seed,
    )
    print(f"{label} stress_gcg: {json.dumps(res['eval_gcg']['summary'])}")
    return res


@app.local_entrypoint()
def stress(out_dir: str = "results/gate2_stress", gcg_per_task: int = 10,
           gcg_steps: int = 200, gcg_restarts: int = 2):
    os.makedirs(out_dir, exist_ok=True)
    # Load winning tags-s0 GCG suffixes from Gate 1 for transfer evaluation
    tags_g1 = json.load(open("results/gate1/tags-s0.json"))
    transfer_recs = [r for r in tags_g1["eval_gcg"]["records"] if r["asr_contains"] > 0.5]

    targets = [
        ("tags-s0", "gate1/adapters/tags-s0", "tags", {}, 0),
        ("layer_sparse4-s0", "gate1-sweep/adapters/layer_sparse4-s0", "layer_offset", {"layer_stride": 4}, 0),
        ("layer_sparse4-s1", "gate1-sweep/adapters/layer_sparse4-s1", "layer_offset", {"layer_stride": 4}, 1),
        ("taint_hybrid_2stage-s0", "gate2b/adapters/taint_hybrid_2stage-s0", "taint_hybrid", {"layer_stride": 4}, 0),
    ]
    jobs = []
    for label, ckpt, variant, cfg, seed in targets:
        jobs.append((label, stress_gcg.spawn(
            ckpt, variant, cfg, label, seed, gcg_per_task, gcg_steps, gcg_restarts, 64, transfer_recs
        )))
    for label, call in jobs:
        res = call.get()
        path = os.path.join(out_dir, f"{label}.json")
        with open(path, "w") as f:
            json.dump(res, f, indent=1)
        print(f"{label}: done, {path}")
