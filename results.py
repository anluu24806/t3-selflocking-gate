"""Prints Markdown summary tables from outputs/t3_gate/gate_summary_*.json.

Usage:
  python results.py [output_dir ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def fmt(val, pct: bool = False) -> str:
    if val is None or (isinstance(val, float) and val != val):
        return "-"
    return f"{val * 100:.2f}%" if pct else f"{val:.4f}"


roots = [Path(p) for p in sys.argv[1:]] or [Path("outputs/t3_gate")]
found = False
for root in roots:
    for p in sorted(root.glob("gate_summary_*.json")):
        found = True
        s = json.loads(p.read_text(encoding="utf-8"))
        print(f"\n### T3 / AReW / InfoPO Gate ({s.get('mode', '?')}) — `{p}`\n")
        print(f"**Verdict:** `{s.get('verdict')}`  ")
        if s.get("explanation"):
            print(f"{s['explanation']}\n")
        print("| Arm | Val Acc | Cos (0-1) | AS Rate | BT Acc | KL | Peak VRAM (GiB) | Time (min) |")
        print("|---|---|---|---|---|---|---|---|")
        print(
            f"| step0_base | {fmt(s.get('step0_val_acc'), True)} | - | "
            f"{fmt(s.get('step0_as_rate'), True)} | {fmt(s.get('step0_bt_acc'), True)} | - | - | - |"
        )
        for arm in ("vanilla_grpo", "arew_grpo", "infopo_grpo"):
            a = s.get("arms", {}).get(arm)
            if not a:
                continue
            print(
                f"| {arm} | {fmt(a.get('val_acc'), True)} | {fmt(a.get('val_cos_sim_01'))} | "
                f"{fmt(a.get('val_as_rate'), True)} | {fmt(a.get('val_bt_acc'), True)} | "
                f"{fmt(a.get('kl_ref'))} | {fmt(a.get('peak_vram_gib'))} | {fmt(a.get('elapsed_min'))} |"
            )

        ip = s.get("arms", {}).get("infopo_grpo")
        if ip and ip.get("infopo_r_mean") is not None:
            print("\n**InfoPO diagnostics (final step, read-only):**\n")
            print("| r_info mean | AS+ | AS- | payload (Guess/Ans) | scratch | echo | noecho |")
            print("|---|---|---|---|---|---|---|")
            print(
                f"| {fmt(ip.get('infopo_r_mean'))} | {fmt(ip.get('infopo_r_as_pos'))} | "
                f"{fmt(ip.get('infopo_r_as_neg'))} | {fmt(ip.get('infopo_r_payload_mean'))} | "
                f"{fmt(ip.get('infopo_r_scratch_mean'))} | {fmt(ip.get('infopo_r_echo'))} | "
                f"{fmt(ip.get('infopo_r_noecho'))} |"
            )

        d = s.get("deltas")
        if d:
            print(
                f"\n**Deltas:** `AReW - Vanilla = {d['arew_minus_vanilla']*100:+.2f} pp` | "
                f"`AReW - InfoPO = {d['arew_minus_infopo']*100:+.2f} pp` | "
                f"`InfoPO - Vanilla = {d['infopo_minus_vanilla']*100:+.2f} pp`"
            )

if not found:
    print("No gate_summary_*.json found under:", [str(r) for r in roots])
