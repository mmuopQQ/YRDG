#!/usr/bin/env python3
import argparse
import csv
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
        return float('-inf')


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

    def key_fn(row):
        return _to_float(row.get(col_map95, 0.0))

    best = max(rows, key=key_fn)
    return {
        "best_epoch": int(_to_float(best.get(col_epoch, 0))),
        "precision": _to_float(best.get(col_precision, 0.0)),
        "recall": _to_float(best.get(col_recall, 0.0)),
        "map50": _to_float(best.get(col_map50, 0.0)),
        "map50_95": _to_float(best.get(col_map95, 0.0)),
    }


def main():
    parser = argparse.ArgumentParser(description="Summarize ablation results into one CSV.")
    parser.add_argument("--plan", type=str, default="configs/ablation/ablation_plan.csv")
    parser.add_argument("--runs-dir", type=str, default="runs/ablation")
    parser.add_argument("--out", type=str, default="outputs/ablation/summary.csv")
    parser.add_argument("--out-pretty", type=str, default="outputs/ablation/summary_pretty.txt")
    parser.add_argument("--topk", type=int, default=20)
    args = parser.parse_args()

    plan_path = Path(args.plan)
    runs_dir = Path(args.runs_dir)
    out_path = Path(args.out)
    pretty_path = Path(args.out_pretty)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pretty_path.parent.mkdir(parents=True, exist_ok=True)

    with plan_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        plan_rows = list(reader)
        plan_fields = reader.fieldnames or []

    module_cols = [c for c in plan_fields if c not in {"exp_name", "enabled_count"}]

    fields = [
        "exp_name",
        *module_cols,
        "enabled_count",
        "status",
        "precision",
        "recall",
        "map50",
        "map50_95",
        "best_epoch",
    ]

    out_rows = []
    for row in plan_rows:
        exp_name = row["exp_name"]
        results_csv = runs_dir / exp_name / "results.csv"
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

        out_rows.append({
            "exp_name": exp_name,
            **{k: row.get(k, "") for k in module_cols},
            "enabled_count": row.get("enabled_count", ""),
            "status": status,
            "precision": parsed["precision"],
            "recall": parsed["recall"],
            "map50": parsed["map50"],
            "map50_95": parsed["map50_95"],
            "best_epoch": parsed["best_epoch"],
        })

    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(out_rows)

    success_rows = [x for x in out_rows if x["status"] == "success"]
    success_rows.sort(
        key=lambda x: (
            _to_float_or_neg_inf(x.get("map50_95", "")),
            _to_float_or_neg_inf(x.get("map50", "")),
            _to_float_or_neg_inf(x.get("recall", "")),
        ),
        reverse=True,
    )

    pretty_lines = []
    pretty_lines.append(f"Summary CSV: {out_path.as_posix()}")
    pretty_lines.append(f"Successful experiments: {len(success_rows)}/{len(out_rows)}")
    pretty_lines.append("")
    pretty_lines.append("Top experiments by mAP@0.5:0.95")
    header = f"{'rank':>5} {'exp_name':<40} {'mAP50_95':>10} {'mAP50':>8} {'P':>8} {'R':>8} {'epoch':>6} {'mods':>4}"
    pretty_lines.append(header)
    pretty_lines.append('-' * len(header))
    for i, row in enumerate(success_rows[: max(args.topk, 1)], start=1):
        pretty_lines.append(
            f"{i:>5} {row['exp_name']:<40}"
            f" {_to_float(row['map50_95']):>10.5f} {_to_float(row['map50']):>8.5f}"
            f" {_to_float(row['precision']):>8.5f} {_to_float(row['recall']):>8.5f}"
            f" {int(_to_float(row['best_epoch'])):>6} {int(_to_float(row['enabled_count'])):>4}"
        )

    if not success_rows:
        pretty_lines.append("No successful experiments yet.")

    pretty_path.write_text('\n'.join(pretty_lines) + '\n', encoding='utf-8')

    success_count = sum(1 for x in out_rows if x["status"] == "success")
    print(f"Summary saved to: {out_path.as_posix()}")
    print(f"Pretty summary saved to: {pretty_path.as_posix()}")
    print(f"Success experiments: {success_count}/{len(out_rows)}")


if __name__ == "__main__":
    main()
