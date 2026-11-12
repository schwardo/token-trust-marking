"""Modal entry point. Each arm runs in its own GPU container, all in parallel.

    modal run attn/modal_app.py                       # all four arms
    modal run attn/modal_app.py --arms tags,offset    # a subset

The base model's weights are read from the HF cache volume's HF cache (already
downloaded there); adapters + results go to this project's own volume.
Results are also written locally to results/<arm>.json.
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
def run(arm: str, cfg: dict, n_train: int, per_task: int) -> dict:
    import torch

    from attn.pipeline import read_jsonl, run_arm, subset_eval

    train_rows = read_jsonl("/app/data/train.jsonl", n_train)
    eval_rows = subset_eval(read_jsonl("/app/data/eval.jsonl"), per_task)
    save = f"/out/adapters/{arm}"
    os.makedirs(save, exist_ok=True)
    res = run_arm(arm, BASE, train_rows, eval_rows, cfg, "cuda", torch.bfloat16, gen_batch=64,
                  save_dir=save if arm != "base" else None)
    with open(f"/out/results-{arm}.json", "w") as f:
        json.dump(res, f, indent=1)
    out_vol.commit()
    return res


@app.local_entrypoint()
def main(arms: str = "base,tags,offset,rotate", n_train: int = 4000, per_task: int = 150, cfg: str = "{}"):
    os.makedirs("results", exist_ok=True)
    calls = {a: run.spawn(a, json.loads(cfg), n_train, per_task) for a in arms.split(",")}
    for a, c in calls.items():
        res = c.get()
        with open(f"results/{a}.json", "w") as f:
            json.dump(res, f, indent=1)
        print(f"{a}: done, results/{a}.json")
