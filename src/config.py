"""Configuration and GPU auto-profiling for T3 Self-Locking <2h Gate.

Automatically adapts micro-batch sizes to A100-40GB, A100-80GB, or G4-96GB
while keeping ALL scientific hyperparameters (effective batch, LR, LoRA,
max_turns, reward, bonus scales, InfoPO params) strictly identical.
"""
from __future__ import annotations

import json
import os
import pathlib
from typing import Any, Dict


def save_json_atomic(path: pathlib.Path, obj: Any) -> None:
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def load_json(path: pathlib.Path) -> Any:
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


def detect_gpu_profile() -> Dict[str, Any]:
    """Detect GPU VRAM and choose safe micro-batch sizes (same effective batch)."""
    import torch

    if not torch.cuda.is_available():
        return {
            "gpu_name": "CPU",
            "total_vram_gib": 0.0,
            "tier": "cpu",
            "rollout_batch_size": 8,
            "train_micro_batch_size": 1,
            "infopo_cf_batch_size": 4,
            "eval_batch_size": 8,
            "attn_impl": "sdpa",
        }

    props = torch.cuda.get_device_properties(0)
    total_gib = props.total_memory / (1024 ** 3)
    name = props.name

    # Pick sdpa universally (PyTorch 2.x native Flash/MemEfficient kernel on Ampere & Blackwell)
    attn_impl = "sdpa"

    if total_gib >= 88.0:
        # RTX PRO 6000 Blackwell / G4 96GB / H100 94GB
        tier = "96gb"
        rollout_bs = 64
        train_mb = 4
        cf_bs = 8
        eval_bs = 64
    elif total_gib >= 70.0:
        # A100-80GB / H100-80GB
        tier = "80gb"
        rollout_bs = 64
        train_mb = 2
        cf_bs = 6
        eval_bs = 50
    elif total_gib >= 35.0:
        # A100-40GB / L40S-48GB
        tier = "40gb"
        rollout_bs = 32
        train_mb = 1
        cf_bs = 3
        eval_bs = 25
    else:
        # T4/L4 fallback (only suitable for tiny smoke)
        tier = "small"
        rollout_bs = 16
        train_mb = 1
        cf_bs = 4
        eval_bs = 16

    return {
        "gpu_name": name,
        "total_vram_gib": round(total_gib, 2),
        "tier": tier,
        "rollout_batch_size": rollout_bs,
        "train_micro_batch_size": train_mb,
        "infopo_cf_batch_size": cf_bs,
        "eval_batch_size": eval_bs,
        "attn_impl": attn_impl,
    }


def get_default_config(mode: str = "gate") -> Dict[str, Any]:
    """Return fixed scientific config matching unimpor/T3 PE-G + InfoPO Table 4.

    Modes:
      - 'smoke': 2 train steps/arm, 20 val prompts (~4-6 min sanity check)
      - 'gate' : 40 train steps/arm, 100 val eval (200 at step 0 & final) (~1.1-1.9h)
      - 'full' : 80 train steps/arm, full 300 val eval (~2.2-3.8h)
    """
    if mode == "smoke":
        total_steps = 2
        prompts_per_step = 4
        group_size = 4
        val_interval = 2
        val_subset = 16
        final_val_subset = 16
        ckpt_every = 2
    elif mode == "gate":
        total_steps = 40
        prompts_per_step = 8
        group_size = 8
        val_interval = 10
        val_subset = 100
        final_val_subset = 300
        ckpt_every = 10
    elif mode == "full":
        total_steps = 80
        prompts_per_step = 8
        group_size = 8
        val_interval = 10
        val_subset = 100
        final_val_subset = 300
        ckpt_every = 10
    else:
        raise ValueError(f"Unknown mode={mode!r}. Choose 'smoke', 'gate', or 'full'.")

    return {
        "mode": mode,
        "seed": 42,
        # Exact official model & dataset from unimpor/T3 ppo_pe_g.sh
        "model_id": "Qwen/Qwen2.5-7B-Instruct",
        "hf_dataset_repo": "WorkingOut/T3_data",
        "train_parquet_rel": "PE-G/train_dtg_S3.parquet",
        "val_parquet_rel": "PE-G/val_dtg_S3.parquet",
        # Exact official PE-G S=3 rollout protocol (ppo_pe_g.sh + arew_spaces.py)
        "task_version": "gated3",
        "max_turns": 10,
        "max_response_length": 512,
        "max_seq_len": 7168,
        "temperature": 1.0,
        "top_p": 1.0,
        "eval_temperature": 0.0,  # greedy for deterministic low-variance gate readout
        "reward_cos_threshold": 0.94,  # exact qa_em.py compute_sim threshold
        # Shared GRPO + LoRA optimization across ALL 3 arms
        "arms": ["vanilla_grpo", "arew_grpo", "infopo_grpo"],
        "total_steps": total_steps,
        "prompts_per_step": prompts_per_step,
        "group_size": group_size,
        "lr": 2e-5,
        "warmup_steps": 4 if total_steps >= 10 else 1,
        "weight_decay": 0.0,
        "max_grad_norm": 1.0,
        "clip_eps": 0.2,
        "kl_coef": 0.01,  # low_var k3 KL against adapter-disabled ref policy
        "kl_clamp": 10.0,
        "lora_r": 32,
        "lora_alpha": 64,
        "lora_dropout": 0.0,
        "lora_target_modules": [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        # Exact AReW PE-G config from unimpor/T3 verl/cmd/pe/ppo_pe_g.sh
        "arew_as_bonus": True,
        "arew_bt_bonus": True,
        "arew_bonus_mode": "minority_fixed",
        "arew_bonus_scale": 0.2,
        # Exact InfoPO config from arXiv:2603.00656 Table 4 & kfq20/InfoPO
        "infopo_placeholder": "No information found.",
        "infopo_beta": 0.5,
        "infopo_gate_temp": 0.05,
        "infopo_baseline_std": 1.0,
        # Mask ONLY the feedback value substring (fairness fix: keeps Guess Round instruction!)
        "infopo_mask_feedback_only": True,
        # Logging, eval & resume
        "val_interval": val_interval,
        "val_subset": val_subset,
        "final_val_subset": final_val_subset,
        "ckpt_every": ckpt_every,
        "save_samples_per_step": 4,
    }


def get_paths(base_dir: str | pathlib.Path) -> Dict[str, pathlib.Path]:
    root = pathlib.Path(base_dir)
    paths = {
        "root": root,
        "data_dir": root / "data" / "PE-G",
        "runs_dir": root / "runs",
        "samples_dir": root / "samples",
        "summary_path": root / "gate_summary.json",
    }
    for k in ("data_dir", "runs_dir", "samples_dir"):
        paths[k].mkdir(parents=True, exist_ok=True)
    return paths
