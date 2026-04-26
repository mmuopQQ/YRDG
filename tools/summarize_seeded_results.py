#!/usr/bin/env python3
import argparse
import csv
import statistics
from pathlib import Path


def _find_col(cols, required_tokens):
    for c in cols:
        c_norm = c.strip().lower()
        if all(t in c_norm for t in required_tokens):
            return c
    return None


def _to_float(x, default=0.0):
    try:
        return float(x)
    except Exception:
        return default


def _to_float_or_neg_inf(x):
    try:
        return float(x)
    except Exception:
        return float("-inf")


def _fmt_float(x):
    if x is None:
        return ""
    return f"{x:.6f}"


def _mean_std(values):
    if not values:
        return None, None
    if len(values) == 1:
        return float(values[0]), 0.0
    return float(statistics.fmean(values)), float(statistics.pstdev(values))


def parse_seed_list(seed_text):
    seeds = []
    for x in seed_text.split(","):
        x = x.strip()
        if not x:
            continue
        seeds.append(int(x))
    if not seeds:
        raise ValueError("No valid seeds were provided.")
    return list(dict.fromkeys(seeds))


def parse_results_csv(results_csv):
    with results_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    if not rows:
        return None

    cols = reader.fieldnames or []
    col_epoch = _find_col(cols, ["epoch"]) or "epoch"
    col_precision = _find_col(cols, ["precision"]) or "metrics/precision"
    col_recall = _find_col(cols, ["recall"]) or "metrics/recall"
    col_map50 = _find_col(cols, ["map", "0.5"]) or "metrics/mAP_0.5"
    col_map95 = _find_col(cols, ["map", "0.5:0.95"]) or "metrics/mAP_0.5:0.95"

    best = max(rows, key=lambda row: _to_float(row.get(col_map95, 0.0)))
    return {
        "best_epoch": int(_to_float(best.get(col_epoch, 0))),
        "precision": _to_float(best.get(col_precision, 0.0)),
        "recall": _to_float(best.get(col_recall, 0.0)),
        "map50": _to_float(best.get(col_map50, 0.0)),
        "map50_95": _to_float(best.get(col_map95, 0.0)),
    }


def main():
    parser = argparse.ArgumentParser(description="Summarize seeded ablation runs with mean/std statistics.")
    parser.add_argument("--plan", type=str, default="configs/ablation/ablation_plan.csv")
    parser.add_argument("--runs-dir", type=str, default="runs/v2")
    parser.add_argument("--seeds", type=str, default="1,2,3", help="comma-separated seed list, e.g. 1,2,3")
    parser.add_argument("--require-all-seeds", action="store_true", help="mark row success only if all seeds succeed")
    parser.add_argument("--out-seed", type=str, default="outputs/v2/summary_seeded.csv")
    parser.add_argument("--out-agg", type=str, default="outputs/v2/summary_seeded_agg.csv")
    parser.add_argument("--out-pretty", type=str, default="outputs/v2/summary_seeded_pretty.txt")
    parser.add_argument("--topk", type=int, default=20)
    args = parser.parse_args()

    seeds = parse_seed_list(args.seeds)
    plan_path = Path(args.plan)
    runs_dir = Path(args.runs_dir)
    out_seed = Path(args.out_seed)
    out_agg = Path(args.out_agg)
    out_pretty = Path(args.out_pretty)

    out_seed.parent.mkdir(parents=True, exist_ok=True)
    out_agg.parent.mkdir(parents=True, exist_ok=True)
    out_pretty.parent.mkdir(parents=True, exist_ok=True)

    with plan_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        plan_rows = list(reader)
        plan_fields = reader.fieldnames or []

    module_cols = [c for c in plan_fields if c not in {"exp_name", "enabled_count"}]

    per_seed_fields = [
        "exp_name",
        "seed",
        "run_name",
        *module_cols,
        "enabled_count",
        "status",
        "precision",
        "recall",
        "map50",
        "map50_95",
        "best_epoch",
    ]

    per_seed_rows = []
    grouped = {}

    for row in plan_rows:
        exp_name = row["exp_name"]
        grouped[exp_name] = {
            "meta": row,
            "records": [],
        }

        for seed in seeds:
            run_name = f"{exp_name}_s{seed}"
            results_csv = runs_dir / run_name / "results.csv"

            if results_csv.exists():
                parsed = parse_results_csv(results_csv)
                if parsed is None:
                    status = "failed"
                    parsed = {"precision": "", "recall": "", "map50": "", "map50_95": "", "best_epoch": ""}
                else:
                    status = "success"
            else:
                status = "failed"
                parsed = {"precision": "", "recall": "", "map50": "", "map50_95": "", "best_epoch": ""}

            module_values = {k: row.get(k, "") for k in module_cols}
            seed_row = {
                "exp_name": exp_name,
                "seed": seed,
                "run_name": run_name,
                **module_values,
                "enabled_count": row.get("enabled_count", ""),
                "status": status,
                "precision": parsed["precision"],
                "recall": parsed["recall"],
                "map50": parsed["map50"],
                "map50_95": parsed["map50_95"],
                "best_epoch": parsed["best_epoch"],
            }
            per_seed_rows.append(seed_row)
            grouped[exp_name]["records"].append(seed_row)

    with out_seed.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=per_seed_fields)
        writer.writeheader()
        writer.writerows(per_seed_rows)

    agg_fields = [
        "exp_name",
        *module_cols,
        "enabled_count",
        "status",
        "n_success_seeds",
        "total_seeds",
        "precision",
        "precision_std",
        "recall",
        "recall_std",
        "map50",
        "map50_std",
        "map50_95",
        "map50_95_std",
        "best_epoch",
        "best_epoch_std",
    ]

    agg_rows = []
    for exp_name, payload in grouped.items():
        meta = payload["meta"]
        records = payload["records"]
        success_records = [r for r in records if r["status"] == "success"]

        n_success = len(success_records)
        total = len(records)
        if args.require_all_seeds:
            status = "success" if n_success == total and total > 0 else "failed"
        else:
            status = "success" if n_success > 0 else "failed"

        precision_vals = [_to_float(r["precision"]) for r in success_records]
        recall_vals = [_to_float(r["recall"]) for r in success_records]
        map50_vals = [_to_float(r["map50"]) for r in success_records]
        map95_vals = [_to_float(r["map50_95"]) for r in success_records]
        epoch_vals = [_to_float(r["best_epoch"]) for r in success_records]

        p_mean, p_std = _mean_std(precision_vals)
        r_mean, r_std = _mean_std(recall_vals)
        m50_mean, m50_std = _mean_std(map50_vals)
        m95_mean, m95_std = _mean_std(map95_vals)
        e_mean, e_std = _mean_std(epoch_vals)

        agg_rows.append({
            "exp_name": exp_name,
            **{k: meta.get(k, "") for k in module_cols},
            "enabled_count": meta.get("enabled_count", ""),
            "status": status,
            "n_success_seeds": n_success,
            "total_seeds": total,
            "precision": _fmt_float(p_mean),
            "precision_std": _fmt_float(p_std),
            "recall": _fmt_float(r_mean),
            "recall_std": _fmt_float(r_std),
            "map50": _fmt_float(m50_mean),
            "map50_std": _fmt_float(m50_std),
            "map50_95": _fmt_float(m95_mean),
            "map50_95_std": _fmt_float(m95_std),
            "best_epoch": _fmt_float(e_mean),
            "best_epoch_std": _fmt_float(e_std),
        })

    agg_rows.sort(
        key=lambda x: (
            0 if x["status"] == "success" else 1,
            -_to_float_or_neg_inf(x.get("map50_95", "")),
            -_to_float_or_neg_inf(x.get("map50", "")),
            -_to_float_or_neg_inf(x.get("recall", "")),
        )
    )

    with out_agg.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=agg_fields)
        writer.writeheader()
        writer.writerows(agg_rows)

    pretty_lines = []
    pretty_lines.append(f"Per-seed summary: {out_seed.as_posix()}")
    pretty_lines.append(f"Aggregated summary: {out_agg.as_posix()}")
    pretty_lines.append(f"Seeds: {','.join(str(s) for s in seeds)}")
    pretty_lines.append(f"Successful experiments: {sum(1 for x in agg_rows if x['status'] == 'success')}/{len(agg_rows)}")
    pretty_lines.append("")
    pretty_lines.append("Top experiments by mAP@0.5:0.95 mean")
    header = (
        f"{'rank':>5} {'exp_name':<40} {'mAP50_95(mean±std)':>20} "
        f"{'mAP50(mean±std)':>18} {'R(mean±std)':>16} {'seed_ok':>8}"
    )
    pretty_lines.append(header)
    pretty_lines.append("-" * len(header))

    success_agg = [x for x in agg_rows if x["status"] == "success"]
    for i, row in enumerate(success_agg[: max(args.topk, 1)], start=1):
        pretty_lines.append(
            f"{i:>5} {row['exp_name']:<40} "
            f"{_to_float(row['map50_95']):>8.5f}±{_to_float(row['map50_95_std']):<8.5f} "
            f"{_to_float(row['map50']):>8.5f}±{_to_float(row['map50_std']):<8.5f} "
            f"{_to_float(row['recall']):>8.5f}±{_to_float(row['recall_std']):<8.5f} "
            f"{row['n_success_seeds']:>3}/{row['total_seeds']:<3}"
        )

    if not success_agg:
        pretty_lines.append("No successful experiments yet.")

    out_pretty.write_text("\n".join(pretty_lines) + "\n", encoding="utf-8")

    print(f"Per-seed summary saved to: {out_seed.as_posix()}")
    print(f"Aggregated summary saved to: {out_agg.as_posix()}")
    print(f"Pretty summary saved to: {out_pretty.as_posix()}")


if __name__ == "__main__":
    main()
