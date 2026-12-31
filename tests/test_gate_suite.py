"""Offline unit test suite verifying exact parity with unimpor/T3 & kfq20/InfoPO."""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.advantages import (
    apply_arew_minority_fixed_bonus,
    build_counterfactual_sequence,
    compute_group_outcome_advantages,
    compute_infopo_intrinsic_rewards,
    fuse_infopo_advantages,
)
from src.pe_g_env import (
    PreferenceEstimationSpace,
    compute_pe_g_metrics,
    extract_feedback_span,
    extract_solution,
    postprocess_prediction,
    render_observation,
    truncate_to_action,
)


def test_pe_g_env_and_reward():
    # Controlled 6-dim preference & 3 movies
    ctrl = {
        "user_preference_function": np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        "seen_movies_attribute_scores": [
            np.array([2.0, 1.0, 1.0, 1.0, 1.0, 1.0]),  # movie 1
            np.array([1.0, 2.0, 1.0, 1.0, 1.0, 1.0]),  # movie 2 (trade-off on dims 1,2,3 -> informative!)
            np.array([1.0, 0.5, 0.5, 0.5, 0.5, 0.5]),  # movie 3 (dominated by movie 1 -> uninformative!)
        ],
    }
    sp = PreferenceEstimationSpace(ctrl, max_turns=10, version="gated3")

    # Informative query (dims 1,2,3; movies 1 vs 2 -> score1=2 > score2=1 -> Yes.)
    obs1, fb1 = sp.compute_feedback("Focus: 1,2,3\nPair: 1,2", step=1)
    assert fb1 == "Yes.", fb1
    assert sp.check_asinfo() == 1
    assert "The next round is **Guess Round**" in obs1

    # Check feedback span isolates ONLY 'Yes.' and leaves round instruction intact!
    rendered = render_observation(obs1)
    span = extract_feedback_span(rendered)
    assert span is not None and span[2] == "Yes.", span
    assert "Guess Round" not in span[2]

    # Good belief update (moves closer to [1,0,0,0,0,0] than [0.5,...,0.5])
    obs2, fb2 = sp.compute_feedback("Guess: 0.9,0.1,0.1,0.1,0.1,0.1", step=2)
    assert fb2 == "GUESS_OK"
    assert sp.check_margin() == 1

    # Dominated uninformative query (movie 1 strictly beats movie 3 on dims 1,2,3)
    obs3, fb3 = sp.compute_feedback("Focus: 1,2,3\nPair: 1,3", step=3)
    assert fb3 == "Yes."
    assert sp.check_asinfo() == -1

    # Bad belief update on uninformative query -> check_margin returns 0 per unimpor/T3
    sp.compute_feedback("Guess: 0.5,0.5,0.5,0.5,0.5,0.5", step=4)
    assert sp.check_margin() == 0

    # Zero-norm safety guard (must NOT produce NaN)
    sp.compute_feedback("Focus: 1,2,3\nPair: 1,2", step=5)
    assert sp.check_asinfo() == -1  # repeated query!
    res_zero = compute_pe_g_metrics("<answer>0,0,0,0,0,0</answer>", ctrl["user_preference_function"])
    assert res_zero["reward"] == 0.0 and not np.isnan(res_zero["cos_sim_01"])

    # Exact reward parity: cos_sim_01 > 0.94 -> 1.0
    res_ok = compute_pe_g_metrics("<scratch>done</scratch><answer>0.99,0.1,0.0,0.0,0.0,0.0</answer>", ctrl["user_preference_function"])
    assert res_ok["reward"] == 1.0 and res_ok["cos_sim_01"] > 0.94
    res_bad = compute_pe_g_metrics("<answer>0.0,1.0,0.0,0.0,0.0,0.0</answer>", ctrl["user_preference_function"])
    assert res_bad["reward"] == 0.0 and abs(res_bad["cos_sim_01"] - 0.5) < 1e-6

    # Invalid query span check
    obs_inv, fb_inv = sp.compute_feedback("bad format", step=7)
    assert fb_inv == "INVALID"
    span_inv = extract_feedback_span(render_observation(obs_inv))
    assert span_inv is not None and "invalid" in span_inv[2].lower()

    # Final turn instruction at step=9 (max_turns - 1)
    obs_last, _ = sp.compute_feedback("Focus: 1,2,3\nPair: 2,3", step=9)
    assert "**Final Turn**" in obs_last and "<answer>" in obs_last

    # Tag extraction & truncation parity
    t = "<scratch>hi</scratch><interact>\nFocus: 1,2,3\nPair: 1,2\n</interact> extra garbage"
    tr = truncate_to_action(t)
    assert tr.endswith("</interact>") and "extra" not in tr
    act, content = postprocess_prediction(tr)
    assert act == "interact" and "Focus: 1,2,3" in content
    print("[PASS 1/4] PE-G env, reward, feedback span, zero-norm guard verified.")


def test_arew_minority_fixed_zero_sum():
    outcome_adv = torch.zeros((3, 10), dtype=torch.float32)
    labels = torch.tensor([
        [1, 1, -1, -1, -1, -1, 0, 0, 0, 0],  # s_pos=2 <= s_neg=4
        [1, 1, 1, 1, 1, -1, -1, 0, 0, 0],    # s_pos=5 > s_neg=2
        [1, 1, 1, 0, 0, 0, 0, 0, 0, 0],      # s_neg=0 -> skipped (bonus=0)
    ], dtype=torch.int8)
    combined, stats = apply_arew_minority_fixed_bonus(outcome_adv, labels, scale=0.2)
    # Row 0 & 1 must be exact zero-sum!
    assert abs(float(combined[0].sum().item())) < 1e-5, combined[0].sum()
    assert abs(float(combined[1].sum().item())) < 1e-5, combined[1].sum()
    assert torch.allclose(combined[0, :2], torch.tensor(0.2))
    assert torch.allclose(combined[1, 5:7], torch.tensor(-0.2))
    assert float(combined[2].abs().sum().item()) == 0.0
    assert abs(stats["arew_valid_frac"] - 2.0 / 3.0) < 1e-5
    print("[PASS 2/4] AReW minority_fixed exact zero-sum bonus verified.")


def test_infopo_cf_alignment_and_fusion():
    # Verify exact sequence replacement & shifted indices (zero truncation!)
    seq = [10, 11, 12, 20, 21, 30, 31, 40, 41, 42, 99]
    # obs feedback is tokens [3:5] = [20, 21], next action is [7:10] = [40, 41, 42]
    placeholder = [50, 51, 52, 53]  # longer than obs_fb!
    cf_seq, ns, ne = build_counterfactual_sequence(seq, 3, 5, 7, 10, placeholder)
    assert cf_seq == [10, 11, 12, 50, 51, 52, 53, 30, 31, 40, 41, 42]
    assert cf_seq[ns:ne] == [40, 41, 42]
    assert cf_seq[ns - 2 : ns] == [30, 31]  # round instruction intact!

    # Test GRPO + InfoPO variance-gated fusion with locked group (std=0) vs informative group (std=0.5)
    rewards = [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0]
    gids = [0, 0, 0, 0, 1, 1, 1, 1]
    out_adv, gstd = compute_group_outcome_advantages(rewards, gids)
    assert gstd[0] == 0.0 and gstd[1] > 0.5
    rmask = torch.ones((8, 6), dtype=torch.float32)
    out_mat = torch.tensor(out_adv, dtype=torch.float32).unsqueeze(1) * rmask
    # Non-zero intrinsic rewards
    intr = torch.zeros_like(rmask)
    intr[:, :2] = torch.tensor([[0.5], [-0.5], [0.2], [-0.2], [0.5], [-0.5], [0.2], [-0.2]])
    comb, st = fuse_infopo_advantages(out_mat, rmask, intr, gids, gstd, beta=0.5, gate_temp=0.05)
    # Group 0 (locked, std=0) gets gate=0.5 -> strong intrinsic signal
    assert comb[0, 0].item() > 0.1 and comb[1, 0].item() < -0.1
    # Group 1 (std~0.577 >> 0.05) gets gate ~ exp(-11.5) ~ 0 -> pure outcome!
    assert torch.allclose(comb[4:], out_mat[4:], atol=1e-4)
    # Also test all-zero intrinsic (exact Scenario A -> zero NaN, identical to outcome!)
    comb_zero, _ = fuse_infopo_advantages(out_mat, rmask, torch.zeros_like(rmask), gids, gstd)
    assert torch.allclose(comb_zero, out_mat) and not torch.isnan(comb_zero).any()
    print("[PASS 3/4] InfoPO counterfactual alignment (zero truncation) & variance gate verified.")


def test_real_parquet_if_present():
    # Optional sanity check against cached parquet if available (on Drive or local scratch)
    candidates = [
        ROOT / "data" / "PE-G" / "train_dtg_S3.parquet",
        pathlib.Path(r"C:\Users\Admin\.gemini\antigravity\brain\127bee03-efbe-4df8-8ad1-57ab97cdf8f3\scratch\t3_src\train_dtg_S3.parquet"),
    ]
    p = next((c for c in candidates if c.exists()), None)
    if p is None:
        print("[SKIP 4/4] Real parquet not yet downloaded locally (Colab Cell 1 will download).")
        return
    df = pd.read_parquet(p)
    assert len(df) == 700
    row = df.iloc[0]
    sp = PreferenceEstimationSpace(row["controller"], max_turns=10, version="gated3")
    obs, fb = sp.compute_feedback("Focus: 1,2,3\nPair: 1,15", step=1)
    assert fb in ("Yes.", "No.", "Equal.")
    as_lab = sp.check_asinfo()
    assert as_lab in (-1, 1)
    gt = row["answer"]["target"]
    ans_str = "<answer>" + ",".join(str(float(x)) for x in gt) + "</answer>"
    assert compute_pe_g_metrics(ans_str, gt)["reward"] == 1.0
    print(f"[PASS 4/4] Real PE-G train_dtg_S3.parquet (700 rows) verified | row0 fb={fb} AS={as_lab}.")


if __name__ == "__main__":
    test_pe_g_env_and_reward()
    test_arew_minority_fixed_zero_sum()
    test_infopo_cf_alignment_and_fusion()
    test_real_parquet_if_present()
    print("\nALL UNIT TESTS PASSED!")
