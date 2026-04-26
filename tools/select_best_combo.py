#!/usr/bin/env python3
import argparse
import csv
import json
from pathlib import Path

NON_MODULE_FIELDS = {
    "exp_name",
    "enabled_count",
    "status",
    "precision",
    "recall",
    "map50",
    "map50_95",
    "best_epoch",
    "n_success_seeds",
    "total_seeds",
    "precision_std",
    "recall_std",
    "map50_std",
    "map50_95_std",
    "best_epoch_std",
}


def _to_float(x):
    try:
        return float(x)
    except Exception:
        return float("-inf")


def main():
    parser = argparse.ArgumentParser(description="Select best experiment from summary.csv.")
    parser.add_argument("--summary", type=str, default="outputs/ablation/summary.csv")
    parser.add_argument("--out-json", type=str, default="outputs/ablation/best_combo.json")
    parser.add_argument("--out-txt", type=str, default="outputs/ablation/best_combo.txt")
    args = parser.parse_args()

    summary_path = Path(args.summary)
    out_json = Path(args.out_json)
    out_txt = Path(args.out_txt)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    with summary_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fields = reader.fieldnames or []

    modules = [k for k in fields if k not in NON_MODULE_FIELDS]

    candidates = [x for x in rows if x.get("status") == "success"]
    if not candidates:
        payload = {
            "exp_name": None,
            "reason": "No successful experiments found.",
        }
        out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        out_txt.write_text("No successful experiments found.\n", encoding="utf-8")
        print("No successful experiments found.")
        return

    candidates.sort(
        key=lambda x: (
            _to_float(x.get("map50_95", "")),
            _to_float(x.get("map50", "")),
            _to_float(x.get("recall", "")),
        ),
        reverse=True,
    )
    best = candidates[0]

    modules_dict = {m: bool(int(float(best.get(m, 0)))) for m in modules}
    payload = {
        "exp_name": best["exp_name"],
        "modules": modules_dict,
        "precision": float(best["precision"]),
        "recall": float(best["recall"]),
        "map50": float(best["map50"]),
        "map50_95": float(best["map50_95"]),
        "best_epoch": int(float(best["best_epoch"])),
    }

    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        f"Best experiment: {payload['exp_name']}",
        f"mAP@0.5: {payload['map50']:.6f}",
        f"mAP@0.5:0.95: {payload['map50_95']:.6f}",
        f"Recall: {payload['recall']:.6f}",
        f"Precision: {payload['precision']:.6f}",
        f"Best epoch: {payload['best_epoch']}",
        "Enabled modules:",
    ]
    for k, v in modules_dict.items():
        lines.append(f"  - {k}: {v}")
    out_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Best combo JSON: {out_json.as_posix()}")
    print(f"Best combo TXT: {out_txt.as_posix()}")


if __name__ == "__main__":
    main()
