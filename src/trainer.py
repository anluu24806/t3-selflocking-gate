"""Single-arm PyTorch LoRA GRPO trainer for PE-G S=3 (supports resume & any GPU 40-96GB)."""
from __future__ import annotations

import gc
import math
import os
import pathlib
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from .advantages import (
    apply_arew_minority_fixed_bonus,
    compute_group_outcome_advantages,
    compute_infopo_intrinsic_rewards,
    fuse_infopo_advantages,
)
from .config import detect_gpu_profile, load_json, save_json_atomic
from .rollout import run_multiturn_rollouts


def ensure_peg_parquets(data_dir: pathlib.Path, cfg: Dict[str, Any]) -> Tuple[pathlib.Path, pathlib.Path]:
    from huggingface_hub import hf_hub_download

    data_dir = pathlib.Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    train_p = data_dir / "train_dtg_S3.parquet"
    val_p = data_dir / "val_dtg_S3.parquet"

    if not train_p.exists():
        dl = hf_hub_download(
            repo_id=cfg["hf_dataset_repo"],
            repo_type="dataset",
            filename=cfg["train_parquet_rel"],
        )
        train_p.write_bytes(pathlib.Path(dl).read_bytes())
    if not val_p.exists():
        dl = hf_hub_download(
            repo_id=cfg["hf_dataset_repo"],
            repo_type="dataset",
            filename=cfg["val_parquet_rel"],
        )
        val_p.write_bytes(pathlib.Path(dl).read_bytes())
    return train_p, val_p


def load_peg_split(parquet_path: pathlib.Path) -> List[Dict[str, Any]]:
    df = pd.read_parquet(parquet_path)
    items = []
    for idx in range(len(df)):
        row = df.iloc[idx]
        prompt_obj = row["prompt"]
        if isinstance(prompt_obj, (list, np.ndarray)):
            prompt_text = prompt_obj[0]["content"]
        else:
            prompt_text = prompt_obj["content"]
        target = row["answer"]["target"] if isinstance(row["answer"], dict) else row["answer"]
        items.append({
            "prompt_key": int(row["key"]),
            "prompt_text": str(prompt_text),
            "controller": row["controller"],
            "target": np.asarray(target, dtype=float),
        })
    return items


def _seq_token_logprobs(
    model,
    ids: torch.Tensor,
    attn_mask: torch.Tensor,
    micro_bs: int,
    with_grad: bool,
    ce_chunk: int = 512,
) -> torch.Tensor:
    """Return per-position log pi(ids[:, t] | ids[:, <t]) of shape (B, L) (col 0 is 0).

    Computes fp32 cross-entropy in chunks along sequence length so peak VRAM stays tiny
    even on A100-40GB with long 10-turn sequences.
    """
    bsz, seq_l = ids.shape
    out_chunks = []
    ctx = torch.enable_grad() if with_grad else torch.no_grad()
    with ctx:
        for i0 in range(0, bsz, micro_bs):
            sub_ids = ids[i0 : i0 + micro_bs]
            sub_msk = attn_mask[i0 : i0 + micro_bs]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=ids.is_cuda):
                logits = model(input_ids=sub_ids, attention_mask=sub_msk, use_cache=False).logits
            shift_targets = sub_ids[:, 1:]
            t_len = seq_l - 1
            nll_parts = []
            for t0 in range(0, t_len, ce_chunk):
                t1 = min(t0 + ce_chunk, t_len)
                lg_c = logits[:, t0:t1, :].float()
                tg_c = shift_targets[:, t0:t1]
                nll_c = F.cross_entropy(
                    lg_c.reshape(-1, lg_c.size(-1)),
                    tg_c.reshape(-1),
                    reduction="none",
                ).view(sub_ids.size(0), t1 - t0)
                nll_parts.append(nll_c)
            nll = torch.cat(nll_parts, dim=1)
            lp = torch.zeros((sub_ids.size(0), seq_l), dtype=torch.float32, device=ids.device)
            lp[:, 1:] = -nll
            out_chunks.append(lp)
    return torch.cat(out_chunks, dim=0)


def _pad_trajectories(trajs: List[Dict[str, Any]], pad_id: int, device: str) -> Dict[str, torch.Tensor]:
    max_l = max(len(t["seq_ids"]) for t in trajs)
    bsz = len(trajs)
    ids = torch.full((bsz, max_l), pad_id, dtype=torch.long, device=device)
    attn = torch.zeros((bsz, max_l), dtype=torch.long, device=device)
    rmask = torch.zeros((bsz, max_l), dtype=torch.float32, device=device)
    alabs = torch.zeros((bsz, max_l), dtype=torch.int8, device=device)
    for i, t in enumerate(trajs):
        l = len(t["seq_ids"])
        ids[i, :l] = torch.tensor(t["seq_ids"], dtype=torch.long, device=device)
        attn[i, :l] = 1
        rmask[i, :l] = torch.tensor(t["response_mask"], dtype=torch.float32, device=device)
        alabs[i, :l] = torch.tensor(t["arew_labels"], dtype=torch.int8, device=device)
    return {"ids": ids, "attn": attn, "rmask": rmask, "alabs": alabs}


def summarize_trajs(trajs: List[Dict[str, Any]], prefix: str = "") -> Dict[str, float]:
    n = max(len(trajs), 1)
    n_as_pos = sum(t["as_pos"] for t in trajs)
    n_as_neg = sum(t["as_neg"] for t in trajs)
    n_bt_pos = sum(t["bt_pos"] for t in trajs)
    n_bt_neg = sum(t["bt_neg"] for t in trajs)
    return {
        f"{prefix}acc": float(np.mean([t["reward"] for t in trajs])),
        f"{prefix}cos_sim_01": float(np.mean([t["cos_sim_01"] for t in trajs])),
        f"{prefix}valid_ans": float(np.mean([float(t["valid_answer"]) for t in trajs])),
        f"{prefix}as_rate": float(n_as_pos / (n_as_pos + n_as_neg)) if (n_as_pos + n_as_neg) > 0 else 0.0,
        f"{prefix}bt_acc": float(n_bt_pos / (n_bt_pos + n_bt_neg)) if (n_bt_pos + n_bt_neg) > 0 else 0.0,
        f"{prefix}repeat_avg": float(np.mean([t["repeat_counts"] for t in trajs])),
        f"{prefix}invalid_fb_avg": float(np.mean([t["invalid_feedbacks"] for t in trajs])),
        f"{prefix}resp_tok_avg": float(np.mean([t["resp_tokens"] for t in trajs])),
        f"{prefix}n": float(len(trajs)),
    }


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_eval_subset(
    model,
    tokenizer,
    val_items: List[Dict[str, Any]],
    cfg: Dict[str, Any],
    eval_bs: int,
    n_eval: int,
    device: str = "cuda",
) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
    sub = val_items[:n_eval]
    exp_items = []
    for g, it in enumerate(sub):
        exp_items.append({**it, "group_id": g})
    trajs = run_multiturn_rollouts(
        model=model,
        tokenizer=tokenizer,
        items=exp_items,
        cfg=cfg,
        rollout_batch_size=eval_bs,
        temperature=0.0,
        do_sample=False,
        device=device,
    )
    return summarize_trajs(trajs, prefix="val_"), trajs


def _load_causal_lm(model_id: str, attn_impl: str):
    """Load bf16 CausalLM safely across transformers 4.49-4.57+ (torch_dtype vs dtype)."""
    try:
        return AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            attn_implementation=attn_impl,
            device_map="cuda:0",
            trust_remote_code=True,
        )
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            attn_implementation=attn_impl,
            device_map="cuda:0",
            trust_remote_code=True,
        )


def run_shared_step0_eval(
    base_dir: pathlib.Path,
    cfg: Dict[str, Any],
    data_dir: Optional[pathlib.Path] = None,
) -> Dict[str, Any]:
    """Evaluate untrained Qwen2.5-7B-Instruct ONCE and cache for all 3 arms."""
    run_root = pathlib.Path(base_dir) / "runs"
    run_root.mkdir(parents=True, exist_ok=True)
    out_path = run_root / "step0_eval.json"
    if out_path.exists():
        cached = load_json(out_path)
        if cached.get("mode") == cfg["mode"]:
            print(f"[STEP-0] Loaded cached baseline from {out_path}")
            return cached

    gpu = detect_gpu_profile()
    print(f"[STEP-0] GPU={gpu['gpu_name']} ({gpu['total_vram_gib']} GiB, tier={gpu['tier']})")
    d_dir = pathlib.Path(data_dir) if data_dir is not None else (pathlib.Path(base_dir) / "data" / "PE-G")
    train_p, val_p = ensure_peg_parquets(d_dir, cfg)
    val_items = load_peg_split(val_p)

    _set_seed(cfg["seed"])
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"], trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = _load_causal_lm(cfg["model_id"], gpu["attn_impl"])
    t0 = time.time()
    n_eval = cfg["final_val_subset"]
    metrics, trajs = run_eval_subset(model, tokenizer, val_items, cfg, gpu["eval_batch_size"], n_eval)
    elapsed = time.time() - t0

    # Save 6 raw sample trajectories so human eyes can inspect immediately!
    sample_path = pathlib.Path(base_dir) / "samples" / "step0_base_samples.json"
    save_json_atomic(sample_path, [
        {
            "prompt_key": t["prompt_key"],
            "reward": t["reward"],
            "cos_sim_01": round(t["cos_sim_01"], 4),
            "as_rate": round(t["as_rate"], 3),
            "bt_acc": round(t["bt_acc"], 3),
            "n_turns": t["n_turns"],
            "full_response_text": t["full_response_text"][:2500],
        }
        for t in trajs[:6]
    ])

    result = {
        "mode": cfg["mode"],
        "model_id": cfg["model_id"],
        "n_val": n_eval,
        "elapsed_sec": round(elapsed, 1),
        "gpu": gpu,
        "metrics": metrics,
        # Also slice subset matching intermediate val_subset
        "metrics_subset": summarize_trajs(trajs[: cfg["val_subset"]], prefix="val_"),
    }
    save_json_atomic(out_path, result)
    print(f"[STEP-0 DONE] {elapsed:.1f}s | {metrics}")
    return result


def train_single_arm(
    arm: str,
    base_dir: pathlib.Path,
    cfg: Dict[str, Any],
    data_dir: Optional[pathlib.Path] = None,
    keep_ckpt: bool = True,
) -> Dict[str, Any]:
    """Train one arm (vanilla_grpo | arew_grpo | infopo_grpo) with atomic resume."""
    assert arm in ("vanilla_grpo", "arew_grpo", "infopo_grpo"), f"Bad arm: {arm}"
    base_dir = pathlib.Path(base_dir)
    arm_dir = base_dir / "runs" / f"{cfg['mode']}_{arm}"
    arm_dir.mkdir(parents=True, exist_ok=True)
    log_path = arm_dir / "train_log.jsonl"
    done_path = arm_dir / "done.json"
    ckpt_dir = arm_dir / "latest_ckpt"

    if done_path.exists():
        print(f"[{arm}] Already completed! Skipping (found {done_path}).")
        return load_json(done_path)

    gpu = detect_gpu_profile()
    print(f"\n=== TRAINING ARM: {arm} | mode={cfg['mode']} | GPU={gpu['gpu_name']} ({gpu['total_vram_gib']} GiB, tier={gpu['tier']}) ===")

    d_dir = pathlib.Path(data_dir) if data_dir is not None else (base_dir / "data" / "PE-G")
    train_p, val_p = ensure_peg_parquets(d_dir, cfg)
    train_items = load_peg_split(train_p)
    val_items = load_peg_split(val_p)

    # Deterministic shared prompt schedule across ALL 3 arms
    sched_rng = random.Random(cfg["seed"])
    prompt_order: List[int] = []
    while len(prompt_order) < cfg["total_steps"] * cfg["prompts_per_step"]:
        idxs = list(range(len(train_items)))
        sched_rng.shuffle(idxs)
        prompt_order.extend(idxs)

    _set_seed(cfg["seed"])
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"], trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id

    base_model = _load_causal_lm(cfg["model_id"], gpu["attn_impl"])
    base_model.config.use_cache = True
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(base_model, "enable_input_require_grads"):
        base_model.enable_input_require_grads()

    start_step = 0
    history: List[Dict[str, Any]] = []
    if (ckpt_dir / "adapter_config.json").exists() and (ckpt_dir / "trainer_state.pt").exists():
        print(f"[{arm}] Resuming from checkpoint {ckpt_dir}...")
        model = PeftModel.from_pretrained(base_model, str(ckpt_dir), is_trainable=True)
        state = torch.load(ckpt_dir / "trainer_state.pt", map_location="cpu", weights_only=False)
        start_step = int(state["step"])
        history = list(state.get("history", []))
        opt_state = state["optimizer"]
    else:
        lora_cfg = LoraConfig(
            r=cfg["lora_r"],
            lora_alpha=cfg["lora_alpha"],
            lora_dropout=cfg["lora_dropout"],
            target_modules=cfg["lora_target_modules"],
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(base_model, lora_cfg)
        opt_state = None

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=cfg["lr"], weight_decay=cfg["weight_decay"], betas=(0.9, 0.999))
    if opt_state is not None:
        optimizer.load_state_dict(opt_state)
        print(f"[{arm}] Restored optimizer state at step {start_step}/{cfg['total_steps']}.")

    # Optional Weights & Biases logging (exact SPFT convention: off unless WANDB_PROJECT is set)
    wb_run = None
    wandb_project = os.environ.get("WANDB_PROJECT", "").strip()
    if wandb_project:
        try:
            import wandb

            wb_mode = "online" if os.environ.get("WANDB_API_KEY") else "offline"
            wb_run = wandb.init(
                project=wandb_project,
                name=f"{cfg['mode']}_{arm}_s{cfg['seed']}",
                config={**cfg, "arm": arm, **gpu},
                dir=str(base_dir),
                resume="allow",
                mode=wb_mode,
            )
            print(f"[{arm}] W&B enabled (project={wandb_project}, mode={wb_mode}).")
        except Exception as exc:
            print(f"[{arm}] W&B disabled ({exc}); logging to train_log.jsonl only.")
            wb_run = None

    # Load cached step-0 val result for curve continuity
    step0_path = base_dir / "runs" / "step0_eval.json"
    step0_metrics = load_json(step0_path)["metrics_subset"] if step0_path.exists() else {}

    t_arm_start = time.time()
    for step in range(start_step + 1, cfg["total_steps"] + 1):
        t_step = time.time()

        # Linear warmup + constant LR (faithful to small-step RL gate)
        lr_scale = min(1.0, step / max(cfg["warmup_steps"], 1))
        cur_lr = cfg["lr"] * lr_scale
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        # 1. Sample exact same prompt batch for all 3 arms
        p_start = (step - 1) * cfg["prompts_per_step"]
        p_idxs = prompt_order[p_start : p_start + cfg["prompts_per_step"]]
        exp_items = []
        for g, pi in enumerate(p_idxs):
            it = train_items[pi]
            for _ in range(cfg["group_size"]):
                exp_items.append({**it, "group_id": g})

        # 2. Multi-turn rollout
        t_ro = time.time()
        model.config.use_cache = True
        trajs = run_multiturn_rollouts(
            model=model,
            tokenizer=tokenizer,
            items=exp_items,
            cfg=cfg,
            rollout_batch_size=gpu["rollout_batch_size"],
            temperature=cfg["temperature"],
            top_p=cfg["top_p"],
            do_sample=True,
        )
        ro_sec = time.time() - t_ro

        # 3. Pad & compute old_logp (current policy) + ref_logp (adapter-disabled -> 0 extra VRAM!)
        packed = _pad_trajectories(trajs, pad_id=pad_id, device="cuda")
        ids, attn, rmask, alabs = packed["ids"], packed["attn"], packed["rmask"], packed["alabs"]
        bsz = ids.size(0)

        t_lp = time.time()
        model.eval()
        model.config.use_cache = False
        old_lp = _seq_token_logprobs(model, ids, attn, micro_bs=gpu["train_micro_batch_size"], with_grad=False)
        with model.disable_adapter():
            ref_lp = _seq_token_logprobs(model, ids, attn, micro_bs=gpu["train_micro_batch_size"], with_grad=False)
        lp_sec = time.time() - t_lp

        # 4. Build arm-specific token-level advantages
        rewards = [t["reward"] for t in trajs]
        g_ids = [t["group_id"] for t in trajs]
        out_adv_list, g_std = compute_group_outcome_advantages(rewards, g_ids)
        out_adv_vec = torch.tensor(out_adv_list, dtype=torch.float32, device="cuda")
        outcome_adv = out_adv_vec.unsqueeze(1) * rmask

        arm_stats: Dict[str, float] = {}
        infopo_sec = 0.0
        n_groups_zero_std = sum(1 for v in g_std.values() if v < 1e-6)
        arm_stats["frac_groups_zero_std"] = float(n_groups_zero_std / max(len(g_std), 1))

        if arm == "vanilla_grpo":
            final_adv = outcome_adv
        elif arm == "arew_grpo":
            final_adv, a_st = apply_arew_minority_fixed_bonus(
                outcome_adv, alabs, scale=cfg["arew_bonus_scale"]
            )
            arm_stats.update(a_st)
        elif arm == "infopo_grpo":
            t_ip = time.time()
            per_traj_ri, ip_diag = compute_infopo_intrinsic_rewards(
                model=model,
                tokenizer=tokenizer,
                trajectories=trajs,
                placeholder_text=cfg["infopo_placeholder"],
                cf_batch_size=gpu["infopo_cf_batch_size"],
                device="cuda",
            )
            infopo_sec = time.time() - t_ip
            int_mat = torch.zeros_like(rmask)
            for i, (traj, ri_map) in enumerate(zip(trajs, per_traj_ri)):
                for t_idx, r_val in ri_map.items():
                    cur_t = traj["turns"][t_idx]
                    a_s, a_e = cur_t["action_start"], cur_t["action_end"]
                    a_len = max(a_e - a_s, 1)
                    # Exact kfq20/InfoPO intrinsic_reward.py L656 attribution
                    int_mat[i, a_s:a_e] = float(r_val) / float(a_len)
            final_adv, f_st = fuse_infopo_advantages(
                outcome_adv=outcome_adv,
                response_mask=rmask,
                intrinsic_rewards=int_mat,
                group_ids=g_ids,
                group_outcome_std=g_std,
                beta=cfg["infopo_beta"],
                gate_temp=cfg["infopo_gate_temp"],
                baseline_std=cfg["infopo_baseline_std"],
            )
            arm_stats.update(ip_diag)
            arm_stats.update(f_st)
        else:
            raise ValueError(arm)

        # 5. Single on-policy PPO/GRPO update epoch (exact token-mean loss over response_mask)
        t_opt = time.time()
        model.train()
        model.config.use_cache = False
        optimizer.zero_grad(set_to_none=True)

        total_resp_toks = float(rmask.sum().item())
        loss_acc = 0.0
        kl_acc = 0.0
        clip_acc = 0.0
        mb = gpu["train_micro_batch_size"]

        if total_resp_toks > 0:
            for i0 in range(0, bsz, mb):
                sub_ids = ids[i0 : i0 + mb]
                sub_msk = attn[i0 : i0 + mb]
                sub_rm = rmask[i0 : i0 + mb]
                if sub_rm.sum().item() == 0:
                    continue
                sub_old = old_lp[i0 : i0 + mb]
                sub_ref = ref_lp[i0 : i0 + mb]
                sub_adv = final_adv[i0 : i0 + mb]

                cur_lp = _seq_token_logprobs(model, sub_ids, sub_msk, micro_bs=sub_ids.size(0), with_grad=True)
                log_ratio = (cur_lp - sub_old).clamp(-10.0, 10.0)
                ratio = torch.exp(log_ratio)
                surr1 = ratio * sub_adv
                surr2 = ratio.clamp(1.0 - cfg["clip_eps"], 1.0 + cfg["clip_eps"]) * sub_adv
                pg_loss = -torch.minimum(surr1, surr2)

                # k3 non-negative low-var KL (clamped against fp overflow)
                diff_ref = (sub_ref - cur_lp).clamp(-cfg["kl_clamp"], cfg["kl_clamp"])
                kl_tok = torch.exp(diff_ref) - diff_ref - 1.0

                tok_loss = (pg_loss + cfg["kl_coef"] * kl_tok) * sub_rm
                mb_loss = tok_loss.sum() / total_resp_toks
                mb_loss.backward()

                loss_acc += float(mb_loss.detach().item())
                kl_acc += float((kl_tok.detach() * sub_rm).sum().item())
                clipped = ((ratio.detach() - 1.0).abs() > cfg["clip_eps"]).float() * sub_rm
                clip_acc += float(clipped.sum().item())

            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, cfg["max_grad_norm"]).item())
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        else:
            grad_norm = 0.0

        opt_sec = time.time() - t_opt
        mean_kl = kl_acc / max(total_resp_toks, 1.0)
        clip_frac = clip_acc / max(total_resp_toks, 1.0)
        peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0

        rec: Dict[str, Any] = {
            "arm": arm,
            "step": step,
            "lr": cur_lr,
            "loss": round(loss_acc, 5),
            "kl_ref": round(mean_kl, 5),
            "clip_frac": round(clip_frac, 4),
            "grad_norm": round(grad_norm, 4),
            "peak_vram_gib": round(peak_vram, 2),
            "sec_total": round(time.time() - t_step, 1),
            "sec_rollout": round(ro_sec, 1),
            "sec_logp": round(lp_sec, 1),
            "sec_infopo": round(infopo_sec, 1),
            "sec_opt": round(opt_sec, 1),
            **summarize_trajs(trajs, prefix="tr_"),
            **arm_stats,
        }

        # Periodic validation
        if step % cfg["val_interval"] == 0 or step == cfg["total_steps"]:
            n_val = cfg["final_val_subset"] if step == cfg["total_steps"] else cfg["val_subset"]
            model.config.use_cache = True
            v_metrics, v_trajs = run_eval_subset(model, tokenizer, val_items, cfg, gpu["eval_batch_size"], n_val)
            rec.update(v_metrics)
            if step == cfg["total_steps"]:
                save_json_atomic(base_dir / "samples" / f"{cfg['mode']}_{arm}_final_samples.json", [
                    {
                        "prompt_key": t["prompt_key"],
                        "reward": t["reward"],
                        "cos_sim_01": round(t["cos_sim_01"], 4),
                        "as_rate": round(t["as_rate"], 3),
                        "bt_acc": round(t["bt_acc"], 3),
                        "n_turns": t["n_turns"],
                        "full_response_text": t["full_response_text"][:2500],
                    }
                    for t in v_trajs[:6]
                ])

        history.append(rec)
        with log_path.open("a", encoding="utf-8") as f:
            import json
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if wb_run is not None:
            wb_metrics = {k: v for k, v in rec.items() if isinstance(v, (int, float)) and math.isfinite(v)}
            wb_run.log(wb_metrics, step=step)

        # Concise readable status line
        extra = ""
        if arm == "infopo_grpo":
            extra = (
                f" | ri={rec.get('infopo_r_mean', 0):.3f}"
                f"(AS+={rec.get('infopo_r_as_pos', float('nan')):.3f},"
                f"AS-={rec.get('infopo_r_as_neg', float('nan')):.3f},"
                f"pay={rec.get('infopo_r_payload_mean', float('nan')):.3f},"
                f"scr={rec.get('infopo_r_scratch_mean', float('nan')):.3f})"
                f" gate={rec.get('infopo_avg_gate', 0):.2f}"
            )
        elif arm == "arew_grpo":
            extra = f" | arew_valid={rec.get('arew_valid_frac', 0):.2f}"
        val_str = f" | VAL acc={rec['val_acc']*100:.1f}% cos={rec['val_cos_sim_01']:.3f} AS={rec['val_as_rate']*100:.1f}% BT={rec['val_bt_acc']*100:.1f}%" if "val_acc" in rec else ""
        print(
            f"[{arm} {step:02d}/{cfg['total_steps']}] "
            f"tr_acc={rec['tr_acc']*100:.1f}% AS={rec['tr_as_rate']*100:.1f}% BT={rec['tr_bt_acc']*100:.1f}% "
            f"zstd={rec['frac_groups_zero_std']*100:.0f}% kl={rec['kl_ref']:.4f} "
            f"t={rec['sec_total']:.1f}s (ro={rec['sec_rollout']:.1f}s) vram={rec['peak_vram_gib']:.1f}G"
            f"{extra}{val_str}",
            flush=True,
        )

        # Save rolling checkpoint
        if step % cfg["ckpt_every"] == 0 or step == cfg["total_steps"]:
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(ckpt_dir))
            torch.save({"step": step, "optimizer": optimizer.state_dict(), "history": history}, ckpt_dir / "trainer_state.pt")

        del ids, attn, rmask, alabs, old_lp, ref_lp, outcome_adv, final_adv, trajs
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    final_rec = history[-1]
    summary = {
        "arm": arm,
        "mode": cfg["mode"],
        "gpu": gpu,
        "total_steps": cfg["total_steps"],
        "elapsed_min": round((time.time() - t_arm_start) / 60.0, 2),
        "step0_subset": step0_metrics,
        "final_metrics": {k: v for k, v in final_rec.items() if k.startswith("val_") or k.startswith("tr_") or k.startswith("infopo_") or k in ("kl_ref", "peak_vram_gib")},
    }
    save_json_atomic(done_path, summary)
    if wb_run is not None:
        wb_run.finish()
    if not keep_ckpt and ckpt_dir.exists():
        import shutil
        shutil.rmtree(ckpt_dir, ignore_errors=True)
    print(f"[{arm} DONE] elapsed={summary['elapsed_min']} min | VAL acc={final_rec.get('val_acc', -1)*100:.2f}%")
    return summary
