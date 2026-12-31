"""Exact advantage & intrinsic-reward computations for all 3 gate arms:
  1. vanilla_grpo : Outcome-only group-relative advantage (no oracle, no intrinsic)
  2. arew_grpo    : Vanilla GRPO + exact unimpor/T3 minority_fixed zero-sum AS+BT bonus (scale=0.2)
  3. infopo_grpo  : Vanilla GRPO + exact kfq20/InfoPO counterfactual log-prob shift (Eq. 2-5)

Also computes read-only diagnostic metrics for InfoPO (without altering training):
  - r_info mean/std on Action->Guess transitions
  - r_info split by AS=+1 vs AS=-1 and BT=+1 vs BT=-1
  - r_info on full next turn vs value-only tokens ('Guess: w1,...,w6' / '<answer>...')
  - r_info correlation with echoing feedback words ('yes'/'no'/'equal') inside <scratch>
"""
from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def compute_group_outcome_advantages(
    rewards: List[float],
    group_ids: List[int],
    eps: float = 1e-6,
) -> Tuple[List[float], Dict[int, float]]:
    """Standard GRPO outcome advantages + per-group reward std."""
    g2r: Dict[int, List[float]] = defaultdict(list)
    for r, g in zip(rewards, group_ids):
        g2r[g].append(float(r))

    g2mean: Dict[int, float] = {}
    g2std: Dict[int, float] = {}
    for g, vals in g2r.items():
        if len(vals) <= 1:
            g2mean[g] = vals[0] if vals else 0.0
            g2std[g] = 0.0
        else:
            arr = np.asarray(vals, dtype=np.float64)
            g2mean[g] = float(arr.mean())
            g2std[g] = float(arr.std(ddof=1))  # PyTorch torch.std default ddof=1

    advs = []
    for r, g in zip(rewards, group_ids):
        advs.append((float(r) - g2mean[g]) / (g2std[g] + eps))
    return advs, g2std


def apply_arew_minority_fixed_bonus(
    outcome_adv: torch.Tensor,
    bonus_labels: torch.Tensor,
    scale: float = 0.2,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Exact minority_fixed zero-sum bonus from unimpor/T3 ray_trainer.py L400-407 & L520-525.

    Args:
      outcome_adv  : (B, L) float tensor (already masked by response_mask)
      bonus_labels : (B, L) int tensor in {-1, 0, +1} (0 on non-response/obs tokens)
    """
    is_pos = bonus_labels.gt(0)
    is_neg = bonus_labels.lt(0)
    s_pos = is_pos.sum(dim=1)
    s_neg = is_neg.sum(dim=1)
    valid = (s_pos > 0) & (s_neg > 0)

    s_pos_f = s_pos.to(outcome_adv.dtype)
    s_neg_f = s_neg.to(outcome_adv.dtype)

    fix_pos_mask = s_pos <= s_neg
    pos_fixed = torch.full((bonus_labels.size(0),), scale, device=bonus_labels.device, dtype=outcome_adv.dtype)
    neg_fixed = torch.full((bonus_labels.size(0),), scale, device=bonus_labels.device, dtype=outcome_adv.dtype)
    neg_from_pos = (s_pos_f / (s_neg_f + eps)) * pos_fixed
    pos_from_neg = (s_neg_f / (s_pos_f + eps)) * neg_fixed
    pos = torch.where(fix_pos_mask, pos_fixed, pos_from_neg)
    neg = torch.where(fix_pos_mask, neg_from_pos, neg_fixed)

    shaped = torch.zeros_like(bonus_labels, dtype=outcome_adv.dtype)
    shaped = torch.where(is_pos, pos.unsqueeze(1).expand_as(shaped), shaped)
    shaped = torch.where(is_neg, -neg.unsqueeze(1).expand_as(shaped), shaped)
    shaped = torch.where(valid.unsqueeze(1), shaped, torch.zeros_like(shaped))

    stats = {
        "arew_valid_frac": float(valid.float().mean().item()),
        "arew_mean_abs_bonus": float(shaped[valid].abs().mean().item()) if valid.any() else 0.0,
    }
    return outcome_adv + shaped, stats


def build_counterfactual_sequence(
    seq_ids: List[int],
    obs_fb_start: int,
    obs_fb_end: int,
    next_act_start: int,
    next_act_end: int,
    placeholder_ids: List[int],
) -> Tuple[List[int], int, int]:
    """Replace ONLY [obs_fb_start:obs_fb_end] with FULL placeholder_ids (zero truncation).

    Returns (cf_seq_upto_next_act_end, cf_next_act_start, cf_next_act_end).
    Note: next_act_start/end shift by delta = len(placeholder_ids) - (obs_fb_end - obs_fb_start).
    """
    assert 0 <= obs_fb_start < obs_fb_end <= next_act_start < next_act_end <= len(seq_ids)
    delta = len(placeholder_ids) - (obs_fb_end - obs_fb_start)
    cf_seq = seq_ids[:obs_fb_start] + list(placeholder_ids) + seq_ids[obs_fb_end:next_act_end]
    return cf_seq, next_act_start + delta, next_act_end + delta


def _find_value_subspan_char(text: str) -> Optional[Tuple[int, int]]:
    """Locate char span of the structured 'Guess: ...' or '<answer>...</answer>' payload."""
    m = re.search(r"Guess:\s*[\d\.\s,]+", text)
    if m:
        return m.start(), m.end()
    m = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
    if m:
        return m.start(1), m.end(1)
    return None


@torch.no_grad()
def compute_infopo_intrinsic_rewards(
    model,
    tokenizer,
    trajectories: List[Dict[str, Any]],
    placeholder_text: str = "No information found.",
    cf_batch_size: int = 8,
    device: str = "cuda",
) -> Tuple[List[Dict[str, float]], Dict[str, float]]:
    """Compute exact InfoPO Eq. 2 turn-level info-gain for every valid Action->Guess/Answer transition.

    Exact attribution matching kfq20/InfoPO intrinsic_reward.py L656:
      r_info(t) = mean_{k in a_{t+1}} [log pi(y_k | h_t, o_t, y_<k) - log pi(y_k | h_t, placeholder, y_<k)]
      Assigned to action_t tokens as r_info(t) / len(action_t).

    Also computes read-only diagnostics splitting:
      - full a_{t+1} shift (used for training)
      - structured Guess/Answer payload-only shift (tests echoing in <scratch>!)
      - shift grouped by oracle AS in {+1,-1} and BT in {+1,-1} (diagnostic only!)
    """
    placeholder_ids = tokenizer.encode(placeholder_text, add_special_tokens=False)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    tasks: List[Dict[str, Any]] = []
    for t_idx, traj in enumerate(trajectories):
        turns = traj["turns"]
        seq_ids = traj["seq_ids"]
        for k in range(len(turns) - 1):
            cur = turns[k]
            nxt = turns[k + 1]
            # Only transitions that actually have an environment feedback span (Action Round -> Guess/Answer)
            fb_span = cur.get("obs_fb_tok_span")
            if fb_span is None:
                continue
            obs_fb_s, obs_fb_e = fb_span
            if obs_fb_e <= obs_fb_s or obs_fb_e > nxt["action_start"]:
                continue
            if nxt["action_end"] <= nxt["action_start"] or nxt["action_end"] > len(seq_ids):
                continue

            # Optional read-only payload mask inside nxt["action_text"]
            nxt_text = nxt.get("action_text", "")
            nxt_len = nxt["action_end"] - nxt["action_start"]
            payload_rel_span = None
            char_span = _find_value_subspan_char(nxt_text)
            if char_span is not None and len(nxt_text) > 0:
                cs, ce = char_span
                # Approximate relative token span using exact re-tokenization prefix
                p_len = len(tokenizer.encode(nxt_text[:cs], add_special_tokens=False))
                e_len = len(tokenizer.encode(nxt_text[:ce], add_special_tokens=False))
                p_len = max(0, min(p_len, nxt_len - 1))
                e_len = max(p_len + 1, min(e_len, nxt_len))
                payload_rel_span = (p_len, e_len)

            # Check if next turn echoed feedback word ('yes'/'no'/'equal')
            raw_fb = str(cur.get("raw_fb", "")).lower().strip(" .")
            echo_flag = 1.0 if (raw_fb in ("yes", "no", "equal") and re.search(rf"\b{raw_fb}\b", nxt_text.lower())) else 0.0

            tasks.append({
                "traj_idx": t_idx,
                "turn_idx": k,
                "seq_ids": seq_ids,
                "obs_fb_s": obs_fb_s,
                "obs_fb_e": obs_fb_e,
                "act_s": cur["action_start"],
                "act_e": cur["action_end"],
                "nxt_s": nxt["action_start"],
                "nxt_e": nxt["action_end"],
                "payload_rel": payload_rel_span,
                "as_label": cur.get("step_label", 0),
                "bt_label": nxt.get("step_label", 0),
                "raw_fb": raw_fb,
                "echo_flag": echo_flag,
            })

    # Per-trajectory dict: turn_idx -> r_info scalar
    per_traj_rinfo: List[Dict[int, float]] = [{} for _ in trajectories]
    diag_all, diag_payload, diag_scratch = [], [], []
    diag_as_pos, diag_as_neg = [], []
    diag_bt_pos, diag_bt_neg = [], []
    diag_echo, diag_noecho = [], []
    diag_invalid = []

    if not tasks:
        return per_traj_rinfo, {"infopo_n_transitions": 0.0}

    was_training = model.training
    model.eval()
    try:
        for b0 in range(0, len(tasks), cf_batch_size):
            chunk = tasks[b0 : b0 + cf_batch_size]
            seqs_with = []
            seqs_cf = []
            metas = []

            for task in chunk:
                s_with = task["seq_ids"][: task["nxt_e"]]
                s_cf, cf_ns, cf_ne = build_counterfactual_sequence(
                    task["seq_ids"],
                    task["obs_fb_s"],
                    task["obs_fb_e"],
                    task["nxt_s"],
                    task["nxt_e"],
                    placeholder_ids,
                )
                seqs_with.append(s_with)
                seqs_cf.append(s_cf)
                metas.append((task, len(s_with), len(s_cf), cf_ns, cf_ne))

            # Left-pad both batches independently (safe for SDPA & FlashAttention)
            def _left_pad(seq_list: List[List[int]]) -> Tuple[torch.Tensor, torch.Tensor]:
                max_l = max(len(x) for x in seq_list)
                ids = torch.full((len(seq_list), max_l), pad_id, dtype=torch.long, device=device)
                msk = torch.zeros((len(seq_list), max_l), dtype=torch.long, device=device)
                for i, x in enumerate(seq_list):
                    ids[i, max_l - len(x) :] = torch.tensor(x, dtype=torch.long, device=device)
                    msk[i, max_l - len(x) :] = 1
                return ids, msk

            ids_w, msk_w = _left_pad(seqs_with)
            ids_c, msk_c = _left_pad(seqs_cf)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=str(device).startswith("cuda")):
                logits_w = model(input_ids=ids_w, attention_mask=msk_w, use_cache=False).logits
                logits_c = model(input_ids=ids_c, attention_mask=msk_c, use_cache=False).logits

            max_lw = ids_w.size(1)
            max_lc = ids_c.size(1)

            for i, (task, lw, lc, cf_ns, cf_ne) in enumerate(metas):
                pad_w = max_lw - lw
                pad_c = max_lc - lc
                ns, ne = task["nxt_s"], task["nxt_e"]
                act_len = ne - ns
                if act_len <= 0:
                    continue

                # Logits predicting tokens [ns:ne] are at positions [ns-1:ne-1]
                lw_slice = logits_w[i, pad_w + ns - 1 : pad_w + ne - 1, :].float()
                lc_slice = logits_c[i, pad_c + cf_ns - 1 : pad_c + cf_ne - 1, :].float()
                tgt = torch.tensor(task["seq_ids"][ns:ne], dtype=torch.long, device=device)

                nll_w = F.cross_entropy(lw_slice, tgt, reduction="none")  # -log p_with
                nll_c = F.cross_entropy(lc_slice, tgt, reduction="none")  # -log p_without
                delta_lp = (nll_c - nll_w).cpu().numpy()  # log p_with - log p_without

                r_info = float(delta_lp.mean())
                per_traj_rinfo[task["traj_idx"]][task["turn_idx"]] = r_info
                diag_all.append(r_info)

                if task["payload_rel"] is not None:
                    ps, pe = task["payload_rel"]
                    p_vals = delta_lp[ps:pe]
                    if len(p_vals) > 0:
                        diag_payload.append(float(p_vals.mean()))
                    # Non-payload (mostly <scratch> reasoning/echoing tokens)
                    s_mask = np.ones(len(delta_lp), dtype=bool)
                    s_mask[ps:pe] = False
                    if s_mask.any():
                        diag_scratch.append(float(delta_lp[s_mask].mean()))

                if task["raw_fb"] == "invalid":
                    diag_invalid.append(r_info)
                else:
                    if task["as_label"] > 0:
                        diag_as_pos.append(r_info)
                    elif task["as_label"] < 0:
                        diag_as_neg.append(r_info)
                    if task["bt_label"] > 0:
                        diag_bt_pos.append(r_info)
                    elif task["bt_label"] < 0:
                        diag_bt_neg.append(r_info)
                    if task["echo_flag"] > 0.5:
                        diag_echo.append(r_info)
                    else:
                        diag_noecho.append(r_info)

            del ids_w, msk_w, ids_c, msk_c, logits_w, logits_c
    finally:
        if was_training:
            model.train()

    def _mean(xs: List[float]) -> float:
        return float(np.mean(xs)) if xs else float("nan")

    def _std(xs: List[float]) -> float:
        return float(np.std(xs)) if len(xs) > 1 else 0.0

    # Extra sanity check: corr(r_info, echo_flag) across valid feedback turns
    diags = {
        "infopo_n_transitions": float(len(diag_all)),
        "infopo_r_mean": _mean(diag_all),
        "infopo_r_std": _std(diag_all),
        "infopo_r_abs_mean": float(np.mean(np.abs(diag_all))) if diag_all else 0.0,
        "infopo_r_payload_mean": _mean(diag_payload),
        "infopo_r_scratch_mean": _mean(diag_scratch),
        "infopo_r_as_pos": _mean(diag_as_pos),
        "infopo_r_as_neg": _mean(diag_as_neg),
        "infopo_r_bt_pos": _mean(diag_bt_pos),
        "infopo_r_bt_neg": _mean(diag_bt_neg),
        "infopo_r_echo": _mean(diag_echo),
        "infopo_r_noecho": _mean(diag_noecho),
        "infopo_r_invalid": _mean(diag_invalid),
    }
    return per_traj_rinfo, diags


def fuse_infopo_advantages(
    outcome_adv: torch.Tensor,
    response_mask: torch.Tensor,
    intrinsic_rewards: torch.Tensor,
    group_ids: List[int],
    group_outcome_std: Dict[int, float],
    beta: float = 0.5,
    gate_temp: float = 0.05,
    baseline_std: float = 1.0,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Exact InfoPO advantage fusion matching kfq20/InfoPO core_algos.py L1183-1301."""
    bsz = outcome_adv.size(0)
    mask = response_mask.bool()

    # 1. Group-standardize non-zero intrinsic rewards across the prompt group
    g2vals: Dict[int, List[float]] = defaultdict(list)
    for i in range(bsz):
        vals = intrinsic_rewards[i][mask[i]]
        nz = vals[vals != 0]
        if nz.numel() > 0:
            g2vals[group_ids[i]].extend(nz.tolist())

    g2mean: Dict[int, float] = {}
    g2std: Dict[int, float] = {}
    for g, vals in g2vals.items():
        if len(vals) == 1:
            g2mean[g] = vals[0]
            g2std[g] = 1.0
        else:
            t = torch.tensor(vals, dtype=torch.float32, device=outcome_adv.device)
            g2mean[g] = float(t.mean().item())
            g2std[g] = float(t.std().item())

    adv_int = torch.zeros_like(intrinsic_rewards, dtype=outcome_adv.dtype)
    for i in range(bsz):
        g = group_ids[i]
        if g in g2mean:
            nz_mask = (intrinsic_rewards[i] != 0) & mask[i]
            adv_int[i][nz_mask] = (intrinsic_rewards[i][nz_mask] - g2mean[g]) / (g2std[g] + eps)

    # 2. Bounded scaling (only downscale if intrinsic_std > max(outcome_std, baseline_std))
    outcome_std = float(outcome_adv[mask].std().item()) + eps if mask.any() else 1.0
    int_std_raw = float(adv_int[mask].std().item()) + eps if mask.any() else 1.0
    target_std = max(outcome_std, baseline_std)
    mag_ratio = min(1.0, target_std / int_std_raw)
    adv_int_scaled = adv_int * mag_ratio

    # 3. Variance gate: high when group outcome std == 0 (locked!), low when outcome discriminates
    gates = torch.zeros((bsz, 1), dtype=outcome_adv.dtype, device=outcome_adv.device)
    for i in range(bsz):
        g_std = float(group_outcome_std.get(group_ids[i], 0.0))
        gates[i, 0] = 1.0 / (1.0 + math.exp(g_std / max(gate_temp, 1e-6)))  # sigmoid(-g_std / T)

    combined = outcome_adv + (beta * gates) * adv_int_scaled

    abs_out = float(outcome_adv[mask].abs().mean().item()) if mask.any() else 0.0
    abs_int = float((beta * gates * adv_int_scaled)[mask].abs().mean().item()) if mask.any() else 0.0
    stats = {
        "infopo_avg_gate": float(gates.mean().item()),
        "infopo_mag_ratio": float(mag_ratio),
        "infopo_int_contrib_frac": abs_int / (abs_out + abs_int + 1e-10),
    }
    return combined, stats
