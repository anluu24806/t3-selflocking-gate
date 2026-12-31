"""Batched multi-turn KV-cache rollout engine for PE-G S=3.

Uses PyTorch + transformers native generate() (zero vLLM/Ray ABI conflict across
A100-40GB, A100-80GB, and G4-96GB Blackwell, AND 100% exact token-level alignment
between rollout generation, AReW bonus labels, InfoPO feedback spans, and PPO log_probs!).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from .pe_g_env import (
    PreferenceEstimationSpace,
    compute_pe_g_metrics,
    extract_feedback_span,
    postprocess_prediction,
    render_initial_prompt,
    render_observation,
    truncate_to_action,
)


def _find_subseq_token_span(
    tokenizer,
    obs_text: str,
    obs_tokens: List[int],
    char_start: int,
    char_end: int,
) -> Optional[Tuple[int, int]]:
    """Map char span [char_start, char_end) inside obs_text to token span inside obs_tokens."""
    if char_start < 0 or char_end <= char_start or not obs_tokens:
        return None
    # Use offset_mapping if fast tokenizer supports it (100% exact!)
    try:
        enc = tokenizer(obs_text, add_special_tokens=False, return_offsets_mapping=True)
        offsets = enc["offset_mapping"]
        if len(offsets) == len(obs_tokens):
            t_start, t_end = None, None
            for i, (s, e) in enumerate(offsets):
                if e <= char_start:
                    continue
                if s >= char_end:
                    break
                if t_start is None:
                    t_start = i
                t_end = i + 1
            if t_start is not None and t_end is not None and t_end > t_start:
                return t_start, t_end
    except Exception:
        pass
    # Fallback: tokenize prefix
    p_toks = tokenizer.encode(obs_text[:char_start], add_special_tokens=False)
    pe_toks = tokenizer.encode(obs_text[:char_end], add_special_tokens=False)
    if len(pe_toks) > len(p_toks) and len(pe_toks) <= len(obs_tokens):
        return len(p_toks), len(pe_toks)
    return None


@torch.no_grad()
def run_multiturn_rollouts(
    model,
    tokenizer,
    items: List[Dict[str, Any]],
    cfg: Dict[str, Any],
    rollout_batch_size: int = 32,
    temperature: float = 1.0,
    top_p: float = 1.0,
    do_sample: bool = True,
    device: str = "cuda",
) -> List[Dict[str, Any]]:
    """Run exact alternating 10-turn PE-G S=3 rollouts for a list of expanded prompt items.

    Each item dict must contain: 'prompt_text', 'controller', 'target', 'group_id', 'prompt_key'.
    Returns list of trajectory dicts with exact token-level turn boundaries, response_mask,
    arew_labels, obs_fb_tok_span, terminal reward, cosine, AS/BT stats.
    """
    max_turns = int(cfg["max_turns"])
    max_resp = int(cfg["max_response_length"])
    max_seq_len = int(cfg["max_seq_len"])
    cos_thr = float(cfg["reward_cos_threshold"])

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    eos_ids = [x for x in {tokenizer.eos_token_id, im_end_id} if isinstance(x, int) and x >= 0]

    was_training = model.training
    model.eval()
    all_trajs: List[Dict[str, Any]] = []

    try:
        for b0 in range(0, len(items), rollout_batch_size):
            batch_items = items[b0 : b0 + rollout_batch_size]
            bsz = len(batch_items)

            spaces = [
                PreferenceEstimationSpace(it["controller"], max_turns=max_turns, version=cfg["task_version"])
                for it in batch_items
            ]
            states: List[Dict[str, Any]] = []
            for it in batch_items:
                init_str = render_initial_prompt(it["prompt_text"])
                init_ids = tokenizer.encode(init_str, add_special_tokens=False)
                states.append({
                    "prompt_len": len(init_ids),
                    "seq_ids": list(init_ids),
                    "response_mask": [0] * len(init_ids),
                    "arew_labels": [0] * len(init_ids),
                    "turns": [],
                    "active": True,
                    "full_response_text": "",
                    "as_pos": 0,
                    "as_neg": 0,
                    "bt_pos": 0,
                    "bt_neg": 0,
                    "valid_actions": 0,
                    "total_action_turns": 0,
                    "total_guess_turns": 0,
                    "invalid_feedbacks": 0,
                    "answer_turn": -1,
                })

            for step in range(1, max_turns + 1):
                active_idxs = [i for i in range(bsz) if states[i]["active"]]
                if not active_idxs:
                    break

                # Left-pad active sequences for batched KV-cache generation
                cur_seqs = [states[i]["seq_ids"] for i in active_idxs]
                max_l = max(len(s) for s in cur_seqs)
                input_ids = torch.full((len(active_idxs), max_l), pad_id, dtype=torch.long, device=device)
                attn_mask = torch.zeros((len(active_idxs), max_l), dtype=torch.long, device=device)
                for row, s in enumerate(cur_seqs):
                    input_ids[row, max_l - len(s) :] = torch.tensor(s, dtype=torch.long, device=device)
                    attn_mask[row, max_l - len(s) :] = 1

                gen_kwargs: Dict[str, Any] = {
                    "max_new_tokens": max_resp,
                    "do_sample": do_sample,
                    "pad_token_id": pad_id,
                    "eos_token_id": eos_ids,
                    "use_cache": True,
                }
                if do_sample:
                    gen_kwargs["temperature"] = temperature
                    gen_kwargs["top_p"] = top_p

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=str(device).startswith("cuda")):
                    out = model.generate(input_ids=input_ids, attention_mask=attn_mask, **gen_kwargs)

                gen_only = out[:, max_l:].cpu().tolist()
                del input_ids, attn_mask, out

                for row, i in enumerate(active_idxs):
                    st = states[i]
                    sp = spaces[i]
                    raw_toks = gen_only[row]

                    # Trim at first eos/pad token
                    trimmed_toks: List[int] = []
                    for tok in raw_toks:
                        if tok in eos_ids or tok == pad_id:
                            break
                        trimmed_toks.append(tok)

                    raw_text = tokenizer.decode(trimmed_toks, skip_special_tokens=True)
                    trunc_text = truncate_to_action(raw_text)
                    # Re-tokenize truncated text + <|im_end|> matching arew_generation.py
                    resp_str_with_end = trunc_text + "<|im_end|>"
                    resp_toks = tokenizer.encode(resp_str_with_end, add_special_tokens=False)
                    if not resp_toks:
                        resp_toks = tokenizer.encode("<|im_end|>", add_special_tokens=False)

                    # Guard total sequence length
                    avail = max_seq_len - len(st["seq_ids"])
                    if avail <= 0:
                        st["active"] = False
                        continue
                    if len(resp_toks) > avail:
                        resp_toks = resp_toks[:avail]

                    action_start = len(st["seq_ids"])
                    action_end = action_start + len(resp_toks)
                    st["seq_ids"].extend(resp_toks)
                    st["response_mask"].extend([1] * len(resp_toks))
                    st["full_response_text"] += trunc_text

                    action_type, content = postprocess_prediction(trunc_text)

                    if action_type == "answer":
                        step_label = 0
                        st["arew_labels"].extend([0] * len(resp_toks))
                        st["active"] = False
                        st["answer_turn"] = step
                        st["turns"].append({
                            "step": step,
                            "action_type": "answer",
                            "action_text": trunc_text,
                            "action_start": action_start,
                            "action_end": action_end,
                            "obs_fb_tok_span": None,
                            "raw_fb": "",
                            "step_label": 0,
                        })
                        continue

                    # Non-answer turn (Action on odd step, Guess on even step)
                    obs_body, raw_fb = sp.compute_feedback(content if action_type == "interact" else "", step)
                    if action_type == "interact":
                        st["valid_actions"] += 1

                    if step % 2 == 1:
                        st["total_action_turns"] += 1
                        if raw_fb == "INVALID":
                            st["invalid_feedbacks"] += 1
                        step_label = int(sp.check_asinfo())
                        if step_label > 0:
                            st["as_pos"] += 1
                        elif step_label < 0:
                            st["as_neg"] += 1
                    else:
                        st["total_guess_turns"] += 1
                        step_label = int(sp.check_margin())
                        if step_label > 0:
                            st["bt_pos"] += 1
                        elif step_label < 0:
                            st["bt_neg"] += 1

                    st["arew_labels"].extend([step_label] * len(resp_toks))

                    obs_fb_tok_span = None
                    if step < max_turns:
                        obs_rendered = render_observation(obs_body)
                        obs_toks = tokenizer.encode(obs_rendered, add_special_tokens=False)
                        obs_start = len(st["seq_ids"])
                        if obs_start + len(obs_toks) <= max_seq_len:
                            if step % 2 == 1:
                                c_span = extract_feedback_span(obs_rendered)
                                if c_span is not None:
                                    rel = _find_subseq_token_span(
                                        tokenizer, obs_rendered, obs_toks, c_span[0], c_span[1]
                                    )
                                    if rel is not None:
                                        obs_fb_tok_span = (obs_start + rel[0], obs_start + rel[1])
                            st["seq_ids"].extend(obs_toks)
                            st["response_mask"].extend([0] * len(obs_toks))
                            st["arew_labels"].extend([0] * len(obs_toks))
                        else:
                            st["active"] = False
                    else:
                        st["active"] = False

                    st["turns"].append({
                        "step": step,
                        "action_type": action_type or "invalid",
                        "action_text": trunc_text,
                        "action_start": action_start,
                        "action_end": action_end,
                        "obs_fb_tok_span": obs_fb_tok_span,
                        "raw_fb": raw_fb,
                        "step_label": step_label,
                    })

            # Score all trajectories in this rollout batch
            for it, sp, st in zip(batch_items, spaces, states):
                res = compute_pe_g_metrics(st["full_response_text"], it["target"], threshold=cos_thr)
                n_as = st["as_pos"] + st["as_neg"]
                n_bt = st["bt_pos"] + st["bt_neg"]
                all_trajs.append({
                    "group_id": it["group_id"],
                    "prompt_key": it["prompt_key"],
                    "seq_ids": st["seq_ids"],
                    "response_mask": st["response_mask"],
                    "arew_labels": st["arew_labels"],
                    "prompt_len": st["prompt_len"],
                    "turns": st["turns"],
                    "full_response_text": st["full_response_text"],
                    "reward": float(res["reward"]),
                    "cos_sim_01": float(res["cos_sim_01"]),
                    "valid_answer": bool(res["valid_answer"]),
                    "as_rate": float(st["as_pos"] / n_as) if n_as > 0 else 0.0,
                    "bt_acc": float(st["bt_pos"] / n_bt) if n_bt > 0 else 0.0,
                    "as_pos": st["as_pos"],
                    "as_neg": st["as_neg"],
                    "bt_pos": st["bt_pos"],
                    "bt_neg": st["bt_neg"],
                    "repeat_counts": sp.repeat_counts,
                    "invalid_feedbacks": st["invalid_feedbacks"],
                    "n_turns": len(st["turns"]),
                    "resp_tokens": int(sum(st["response_mask"])),
                    "answer_turn": st["answer_turn"],
                })
    finally:
        if was_training:
            model.train()

    return all_trajs
