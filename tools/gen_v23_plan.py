#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path

MODULE_FIELDS = [
    "p2_head",
    "wbifpn",
    "af_head",
    "tal_assign",
    "dfl_qfl",
    "selective_attention",
    "wbifpn_depth2",
    "p2_lite_inject",
    "c3tr_p5",
    "repconv_neck",
    "attn_high_only",
]


def make_row(exp_name, **updates):
    flags = {k: 0 for k in MODULE_FIELDS}
    for k, v in updates.items():
        if k not in flags:
            raise KeyError(f"Unknown module flag: {k}")
        flags[k] = int(v)

    # Keep legacy selective_attention off in V23 unless explicitly enabled.
    if flags["attn_high_only"] and flags["selective_attention"]:
        raise ValueError(f"{exp_name}: attn_high_only and selective_attention cannot both be 1")

    enabled_count = sum(flags.values())
    return {
        "exp_name": exp_name,
        **flags,
        "enabled_count": enabled_count,
    }


def main():
    parser = argparse.ArgumentParser(description="Generate a fixed V23 structural experiment plan.")
    parser.add_argument("--out", type=str, default="configs/v23/v23_plan.csv", help="output csv path")
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows = [
        # Baseline references
        make_row("baseline"),
        make_row("v23_base", wbifpn=1, af_head=1, tal_assign=1),

        # Single structural upgrades over v23_base
        make_row("v23_wb2", wbifpn=1, af_head=1, tal_assign=1, wbifpn_depth2=1),
        make_row("v23_c3tr", wbifpn=1, af_head=1, tal_assign=1, c3tr_p5=1),
        make_row("v23_attn_hi", wbifpn=1, af_head=1, tal_assign=1, attn_high_only=1),
        make_row("v23_repneck", wbifpn=1, af_head=1, tal_assign=1, repconv_neck=1),
        make_row("v23_p2lite", wbifpn=1, af_head=1, tal_assign=1, p2_lite_inject=1),

        # Double combinations
        make_row("v23_wb2_c3tr", wbifpn=1, af_head=1, tal_assign=1, wbifpn_depth2=1, c3tr_p5=1),
        make_row("v23_wb2_attn", wbifpn=1, af_head=1, tal_assign=1, wbifpn_depth2=1, attn_high_only=1),
        make_row("v23_wb2_repneck", wbifpn=1, af_head=1, tal_assign=1, wbifpn_depth2=1, repconv_neck=1),
        make_row("v23_c3tr_attn", wbifpn=1, af_head=1, tal_assign=1, c3tr_p5=1, attn_high_only=1),
        make_row("v23_c3tr_p2lite", wbifpn=1, af_head=1, tal_assign=1, c3tr_p5=1, p2_lite_inject=1),

        # Triple/quad combinations
        make_row("v23_wb2_c3tr_attn", wbifpn=1, af_head=1, tal_assign=1, wbifpn_depth2=1, c3tr_p5=1, attn_high_only=1),
        make_row("v23_wb2_c3tr_p2lite", wbifpn=1, af_head=1, tal_assign=1, wbifpn_depth2=1, c3tr_p5=1, p2_lite_inject=1),
        make_row("v23_wb2_attn_p2lite", wbifpn=1, af_head=1, tal_assign=1, wbifpn_depth2=1, attn_high_only=1, p2_lite_inject=1),
        make_row("v23_wb2_c3tr_repneck", wbifpn=1, af_head=1, tal_assign=1, wbifpn_depth2=1, c3tr_p5=1, repconv_neck=1),
        make_row(
            "v23_full",
            wbifpn=1,
            af_head=1,
            tal_assign=1,
            wbifpn_depth2=1,
            c3tr_p5=1,
            attn_high_only=1,
            p2_lite_inject=1,
        ),
    ]

    # Deterministic order: references first, then by enabled_count, then name.
    ref_names = {"baseline", "v23_base"}
    refs = [r for r in rows if r["exp_name"] in ref_names]
    others = [r for r in rows if r["exp_name"] not in ref_names]
    others.sort(key=lambda x: (x["enabled_count"], x["exp_name"]))
    rows = refs + others

    names = [r["exp_name"] for r in rows]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate experiment names found in V23 plan.")

    headers = ["exp_name", *MODULE_FIELDS, "enabled_count"]
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)

    print(f"V23 experiments: {len(rows)}")
    print("References: baseline, v23_base")
    print(f"Plan saved to: {out_path.as_posix()}")


if __name__ == "__main__":
    main()
