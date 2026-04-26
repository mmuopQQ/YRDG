#!/usr/bin/env python3
import argparse
import csv
from itertools import product
from math import comb
from pathlib import Path

MODULE_ORDER = [
    "p2_head",
    "wbifpn",
    "af_head",
    "tal_assign",
    "dfl_qfl",
    "selective_attention",
]

MODULE_SHORT = {
    "p2_head": "p2",
    "wbifpn": "wbifpn",
    "af_head": "af",
    "tal_assign": "tal",
    "dfl_qfl": "dflqfl",
    "selective_attention": "sattn",
}


def build_exp_name(flags):
    enabled = [MODULE_SHORT[m] for m in MODULE_ORDER if flags[m] == 1]
    return "baseline" if not enabled else f"exp_{'_'.join(enabled)}"


def main():
    parser = argparse.ArgumentParser(description="Generate ablation combinations for 6 module switches.")
    parser.add_argument("--out", type=str, default="configs/ablation/ablation_plan.csv", help="output csv path")
    parser.add_argument(
        "--max-comb-size",
        type=int,
        default=-1,
        help="maximum number of enabled modules per experiment, -1 means no limit",
    )
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for bits in product([0, 1], repeat=len(MODULE_ORDER)):
        enabled = sum(bits)
        if args.max_comb_size >= 0 and enabled > args.max_comb_size:
            continue

        flags = {k: int(v) for k, v in zip(MODULE_ORDER, bits)}
        exp_name = build_exp_name(flags)
        row = {
            "exp_name": exp_name,
            **flags,
            "enabled_count": enabled,
        }
        rows.append(row)

    rows.sort(key=lambda r: (r["enabled_count"], r["exp_name"]))

    headers = ["exp_name", *MODULE_ORDER, "enabled_count"]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)

    n = len(MODULE_ORDER)
    print(f"Total modules: {n}")
    print("Baseline count: 1")
    for k in range(1, n + 1):
        if args.max_comb_size >= 0 and k > args.max_comb_size:
            break
        print(f"{k}-module combinations: {comb(n, k)}")
    print(f"Total experiments: {len(rows)}")
    print(f"Plan saved to: {out_path.as_posix()}")


if __name__ == "__main__":
    main()
