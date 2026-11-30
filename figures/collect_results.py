#!/usr/bin/env python3
"""Collect every number used in the paper's result figures/tables into results.json.

Reads the frozen-checkpoint evaluation outputs produced by
handoff/inhand-foundation-model/scripts/{build_stage2_manifests,run_eval_tasks_5090}.py.
All `_r50` tags use 50 randomized starts per hand x object x mode cell; untagged
checkpoints before iteration 8500 were evaluated with 10 starts per cell.
"""
import json
import re
from pathlib import Path
from statistics import fmean as mean

OUT = Path(__file__).resolve().parent
EVAL = Path("/home/yin/DexManipulation/Cross-in-hand/handoff/inhand-foundation-model/outputs/rss_stage2")
HANDS = ("revo3", "leap", "allegro", "wuji", "shadow", "sharpa")
CORE = ("axis_x", "axis_y", "world_z", "random_3d", "random_3d_hold")
STEPS_PER_ITER_FOUNDATION = 4 * 4320 * 16  # 4 ranks x 4320 worlds x 16-step rollouts
STEPS_PER_ITER_PER_HAND = 4 * 720 * 16  # foundation transitions per hand per update


def hand_row(tag, h):
    d = EVAL / tag
    out = {}
    for split, sub, pfx in (("zero_oh", "all", "s30"), ("std", "all", "std"), ("ycb49_palm3d_zoh", "unseen_ycb_38", "u38")):
        for m in CORE:
            p = d / split / f"{m}_{h}.json"
            if not p.is_file():
                continue
            v = json.loads(p.read_text())[m][h]["subsets"][sub]
            out[f"{pfx}_{m}_360"] = 100 * v["full_turn_360_rate"]
            out[f"{pfx}_{m}_90"] = 100 * v["h2_90_rate"]
            out[f"{pfx}_{m}_hits"] = v["mean_hits"]
            out[f"{pfx}_{m}_hit10"] = 100 * v["hit_10deg_rate"]
            out[f"{pfx}_{m}_hold"] = 100 * v["hold_1s_10deg_rate"]
            out[f"{pfx}_{m}_drop"] = 100 * (1.0 - v["zero_drop_rate"])
            out[f"{pfx}_{m}_cos"] = v["axis_purity_cos"]
        drops = [out.get(f"{pfx}_{m}_drop") for m in CORE[:4]]
        if all(x is not None for x in drops):
            out[f"{pfx}_drop"] = mean(drops)
    for ch_dir, sub, pfx in (("chaining", "all", "s30"), ("chaining_ycb49_palm3d", "unseen_ycb_38", "u38")):
        for ax in ("negx", "negy"):
            p = d / ch_dir / f"chain_{ax}_{h}.json"
            if p.is_file():
                out[f"{pfx}_ch_{ax}"] = 100 * json.loads(p.read_text())[h]["subsets"][sub]["full_3stage_rate"]
    for m in ("diag_-x-y", "diag_xz", "diag_yz", "diag_xyz", "diag_xy"):
        p = d / "oblique_zero_oh" / f"{m}_{h}.json"
        if p.is_file():
            out[f"obl_{m}"] = 100 * json.loads(p.read_text())[m][h]["subsets"]["all"]["full_turn_360_rate"]
    return out


def macro(rows):
    keys = set().union(*[r.keys() for r in rows])
    return {k: mean([r[k] for r in rows if k in r]) for k in keys if sum(k in r for r in rows) == len(rows)}


def scaling():
    pts = []
    for d in sorted(EVAL.glob("v6_4mode_4g_*")):
        m = re.fullmatch(r"v6_4mode_4g_(\d+)(_r50)?", d.name)
        if not m or not (d / "summary.json").is_file():
            continue
        s = json.loads((d / "summary.json").read_text())
        z = s.get("zero_oh", {}).get("all", {})
        u = s.get("ycb49_palm3d_zoh", {}).get("unseen_ycb_38", {})
        if not z or "axis_x" not in z or z["axis_x"].get("hands", 0) < 6:
            continue
        it = int(m.group(1))
        row = {
            "iter": it,
            "repeats": 50 if m.group(2) else 10,
            "transitions_B": it * STEPS_PER_ITER_FOUNDATION / 1e9,
            "s30_x": 100 * z["axis_x"]["full_turn_360_rate"],
            "s30_y": 100 * z["axis_y"]["full_turn_360_rate"],
            "s30_z": 100 * z["world_z"]["full_turn_360_rate"],
            "s30_3d_hits": z["random_3d"]["mean_hits"],
        }
        if u and u.get("axis_x", {}).get("hands", 0) == 6 and u.get("world_z", {}).get("hands", 0) == 6:
            row.update(
                u38_x=100 * u["axis_x"]["full_turn_360_rate"],
                u38_y=100 * u["axis_y"]["full_turn_360_rate"],
                u38_z=100 * u["world_z"]["full_turn_360_rate"],
            )
        ch = s.get("chaining", {})
        if "negy" in ch:
            row["s30_chain"] = 100 * mean([ch[a]["all"]["full_3stage_rate"] for a in ch])
        pts.append(row)
    # keep the r50 evaluation when both protocols exist for an iteration
    best = {}
    for p in pts:
        if p["iter"] not in best or p["repeats"] > best[p["iter"]]["repeats"]:
            best[p["iter"]] = p
    return [best[k] for k in sorted(best)]


def main():
    res = {"hands": HANDS, "scaling": scaling(), "per_hand": {}, "macro": {}}
    tags = {
        "found_4k": "v6_4mode_4g_4000_r50",
        "found_10k": "v6_4mode_4g_10000_r50",
        "found_12k": "v6_4mode_4g_12000_r50",
        "abl_full": "abl4m_full_ctrl_4000_r50",
        "student_clean": "student_12k_clean_r50",
        "student_pose": "student_12k_pose_r50",
    }
    for key, tag in tags.items():
        rows = {h: hand_row(tag, h) for h in HANDS}
        res["per_hand"][key] = rows
        res["macro"][key] = macro(list(rows.values()))
    res["revo3_specialist_iter"] = None
    for it in ("4000", "10000"):
        rows = {}
        for h in HANDS:
            tag = f"spec4m_hand_{h}_{it}_r50"
            if h == "revo3" and it == "10000":
                # the Revo3 specialist trains slowest; use its most recent fully evaluated checkpoint
                for cand in ("10000", "9000", "5000"):
                    d = EVAL / f"spec4m_hand_revo3_{cand}_r50"
                    if d.is_dir() and len(list(d.rglob("*_revo3.json"))) >= 14:
                        tag = d.name
                        res["revo3_specialist_iter"] = int(cand)
                        break
            if (EVAL / tag).is_dir():
                rows[h] = hand_row(tag, h)
        res["per_hand"][f"spec_{it[:-3]}k"] = rows
        res["macro"][f"spec_{it[:-3]}k"] = macro(list(rows.values()))
    for tag in ("spec4m_mode_x_4000_r50", "spec4m_mode_y_4000_r50", "spec4m_mode_z_4000_r50",
                "spec4m_mode_3d_4000_r50", "spec4m_mode_3d_6500_r50", "abl4m_flat_obs_mlp_4000_r50",
                "abl4m_no_attn_film_4000_r50", "abl4m_single_critic_4000_r50", "abl4m_no_role_routing_4000_r50",
                "abl4m_no_cradle_tanh_4000_r50", "abl4m_no_pose_spring_4000_r50", "abl4m_no_temporal_4000_r50",
                "abl4m_no_pointnet_4000_r50", "abl4m_no_tangent_4000_r50", "abl4m_no_ulnar_wall_4000_r50"):
        rows = {h: hand_row(tag, h) for h in HANDS}
        res["per_hand"][tag] = rows
        res["macro"][tag] = macro(list(rows.values()))
    (OUT / "results.json").write_text(json.dumps(res, indent=1, sort_keys=True))
    print("scaling points:", [(p["iter"], p["repeats"]) for p in res["scaling"]])


if __name__ == "__main__":
    main()
