"""Isolated subprocess CLI runner & cold pre-registered gate verdict printer."""
from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any, Dict

from .config import get_default_config, load_json, save_json_atomic
from .trainer import run_shared_step0_eval, train_single_arm


def compute_gate_verdict(base_dir: pathlib.Path, cfg: Dict[str, Any]) -> Dict[str, Any]:
    runs = pathlib.Path(base_dir) / "runs"
    step0 = load_json(runs / "step0_eval.json") if (runs / "step0_eval.json").exists() else {}
    arms_data = {}
    for arm in cfg["arms"]:
        p = runs / f"{cfg['mode']}_{arm}" / "done.json"
        if p.exists():
            arms_data[arm] = load_json(p)

    out: Dict[str, Any] = {
        "mode": cfg["mode"],
        "step0_val_acc": step0.get("metrics", {}).get("val_acc"),
        "step0_as_rate": step0.get("metrics", {}).get("val_as_rate"),
        "step0_bt_acc": step0.get("metrics", {}).get("val_bt_acc"),
        "arms": {},
        "verdict": "INCOMPLETE",
        "explanation": "",
    }
    for arm, d in arms_data.items():
        fm = d["final_metrics"]
        out["arms"][arm] = {
            "val_acc": fm.get("val_acc"),
            "val_cos_sim_01": fm.get("val_cos_sim_01"),
            "val_as_rate": fm.get("val_as_rate"),
            "val_bt_acc": fm.get("val_bt_acc"),
            "kl_ref": fm.get("kl_ref"),
            "elapsed_min": d.get("elapsed_min"),
            "peak_vram_gib": fm.get("peak_vram_gib"),
            "infopo_r_mean": fm.get("infopo_r_mean"),
            "infopo_r_as_pos": fm.get("infopo_r_as_pos"),
            "infopo_r_as_neg": fm.get("infopo_r_as_neg"),
            "infopo_r_payload_mean": fm.get("infopo_r_payload_mean"),
            "infopo_r_scratch_mean": fm.get("infopo_r_scratch_mean"),
            "infopo_r_echo": fm.get("infopo_r_echo"),
            "infopo_r_noecho": fm.get("infopo_r_noecho"),
        }

    if all(a in out["arms"] for a in ("vanilla_grpo", "arew_grpo", "infopo_grpo")):
        v_acc = out["arms"]["vanilla_grpo"]["val_acc"]
        a_acc = out["arms"]["arew_grpo"]["val_acc"]
        i_acc = out["arms"]["infopo_grpo"]["val_acc"]
        gap_lock = a_acc - v_acc
        gap_infopo_vs_arew = a_acc - i_acc
        gap_infopo_vs_van = i_acc - v_acc

        out["deltas"] = {
            "arew_minus_vanilla": round(gap_lock, 4),
            "arew_minus_infopo": round(gap_infopo_vs_arew, 4),
            "infopo_minus_vanilla": round(gap_infopo_vs_van, 4),
        }

        if gap_lock < 0.10:
            out["verdict"] = "REPRO_NOT_LOCKED_YET"
            out["explanation"] = (
                f"AReW - Vanilla = {gap_lock*100:+.1f} pp (< 10 pp). Either step budget too short "
                "or LR too conservative — inspect step curves & AS/BT before deciding."
            )
        elif gap_infopo_vs_arew <= 0.10:
            out["verdict"] = "KILL_INFOPO_SOLVES_SEL"
            out["explanation"] = (
                f"InfoPO ({i_acc*100:.1f}%) closed the gap with oracle AReW ({a_acc*100:.1f}%, diff {gap_infopo_vs_arew*100:+.1f} pp) "
                f"vs locked Vanilla ({v_acc*100:.1f}%). InfoPO already solves PE-G S=3 without oracle critiques -> STOP early!"
            )
        else:
            out["verdict"] = "GO_INFOPO_FAILS_UNDER_SEL"
            out["explanation"] = (
                f"SeL confirmed (AReW {a_acc*100:.1f}% vs Vanilla {v_acc*100:.1f}%, gap {gap_lock*100:+.1f} pp) AND "
                f"InfoPO STILL lags AReW by {gap_infopo_vs_arew*100:.1f} pp (InfoPO={i_acc*100:.1f}%). "
                "Inspect infopo_r_as_pos vs as_neg and payload vs scratch to diagnose Scenario A vs B, then replicate on Tau2-Telecom solo!"
            )

    save_json_atomic(pathlib.Path(base_dir) / f"gate_summary_{cfg['mode']}.json", out)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", required=True)
    parser.add_argument("--data-dir", default=None, help="Optional shared PE-G parquet dir (defaults to <base-dir>/data/PE-G)")
    parser.add_argument("--mode", default="gate", choices=["smoke", "gate", "full"])
    parser.add_argument("--task", required=True, choices=["step0", "vanilla_grpo", "arew_grpo", "infopo_grpo", "summary"])
    parser.add_argument("--keep-ckpt", type=int, default=1, help="1: keep latest_ckpt after done, 0: delete to save disk")
    args = parser.parse_args()

    cfg = get_default_config(args.mode)
    base_dir = pathlib.Path(args.base_dir)
    data_dir = pathlib.Path(args.data_dir) if args.data_dir else None

    if args.task == "step0":
        run_shared_step0_eval(base_dir, cfg, data_dir=data_dir)
    elif args.task in ("vanilla_grpo", "arew_grpo", "infopo_grpo"):
        train_single_arm(args.task, base_dir, cfg, data_dir=data_dir, keep_ckpt=bool(args.keep_ckpt))
    elif args.task == "summary":
        res = compute_gate_verdict(base_dir, cfg)
        print("=" * 82)
        print(f"PRE-REGISTERED T3 / AReW / InfoPO GATE VERDICT: {res['verdict']}")
        print("=" * 82)
        print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
