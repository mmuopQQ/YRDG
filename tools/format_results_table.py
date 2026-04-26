#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path


def find_col(cols, tokens):
    for c in cols:
        c_norm = c.strip().lower()
        if all(t in c_norm for t in tokens):
            return c
    return None


def to_float(v, default=0.0):
    try:
        return float(v)
    except Exception:
        return default


def fmt(v, width=9, prec=5):
    if v is None:
        return f"{'-':>{width}}"
    return f"{v:>{width}.{prec}f}"


def main():
    parser = argparse.ArgumentParser(description="Format one YOLO results.csv into a readable txt table.")
    parser.add_argument("--results", required=True, type=str, help="path to runs/.../results.csv")
    parser.add_argument("--out", required=True, type=str, help="output txt path")
    parser.add_argument("--topk", type=int, default=10, help="top-k epochs by mAP@0.5:0.95")
    args = parser.parse_args()

    results_path = Path(args.results)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not results_path.exists():
        out_path.write_text(f"results.csv not found: {results_path.as_posix()}\n", encoding="utf-8")
        print(f"results.csv not found: {results_path.as_posix()}")
        return

    with results_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        cols = reader.fieldnames or []

    if not rows:
        out_path.write_text(f"results.csv is empty: {results_path.as_posix()}\n", encoding="utf-8")
        print(f"results.csv is empty: {results_path.as_posix()}")
        return

    c_epoch = find_col(cols, ["epoch"]) or "epoch"
    c_p = find_col(cols, ["precision"]) or "metrics/precision"
    c_r = find_col(cols, ["recall"]) or "metrics/recall"
    c_map50 = find_col(cols, ["map", "0.5"]) or "metrics/mAP_0.5"
    c_map95 = find_col(cols, ["map", "0.5:0.95"]) or "metrics/mAP_0.5:0.95"
    c_box = find_col(cols, ["train", "box", "loss"]) or "train/box_loss"
    c_obj = find_col(cols, ["train", "obj", "loss"]) or "train/obj_loss"
    c_cls = find_col(cols, ["train", "cls", "loss"]) or "train/cls_loss"

    parsed = []
    for row in rows:
        parsed.append({
            "epoch": int(to_float(row.get(c_epoch, 0))),
            "p": to_float(row.get(c_p, 0.0)),
            "r": to_float(row.get(c_r, 0.0)),
            "map50": to_float(row.get(c_map50, 0.0)),
            "map95": to_float(row.get(c_map95, 0.0)),
            "box": to_float(row.get(c_box, 0.0)) if c_box in row else None,
            "obj": to_float(row.get(c_obj, 0.0)) if c_obj in row else None,
            "cls": to_float(row.get(c_cls, 0.0)) if c_cls in row else None,
        })

    best = max(parsed, key=lambda x: x["map95"])
    last = parsed[-1]
    topk = sorted(parsed, key=lambda x: x["map95"], reverse=True)[: max(args.topk, 1)]

    lines = []
    lines.append(f"Results file: {results_path.as_posix()}")
    lines.append(f"Total epochs logged: {len(parsed)}")
    lines.append("")

    lines.append("Best epoch by mAP@0.5:0.95")
    lines.append(
        f"epoch={best['epoch']}, P={best['p']:.5f}, R={best['r']:.5f}, "
        f"mAP@0.5={best['map50']:.5f}, mAP@0.5:0.95={best['map95']:.5f}"
    )
    lines.append("Last epoch")
    lines.append(
        f"epoch={last['epoch']}, P={last['p']:.5f}, R={last['r']:.5f}, "
        f"mAP@0.5={last['map50']:.5f}, mAP@0.5:0.95={last['map95']:.5f}"
    )
    lines.append("")

    header = (
        f"{'rank':>5} {'epoch':>6} {'P':>9} {'R':>9} {'mAP50':>9} {'mAP50_95':>10}"
        f" {'box':>9} {'obj':>9} {'cls':>9}"
    )
    lines.append("Top epochs by mAP@0.5:0.95")
    lines.append(header)
    lines.append("-" * len(header))

    for i, row in enumerate(topk, start=1):
        lines.append(
            f"{i:>5} {row['epoch']:>6}"
            f" {row['p']:>9.5f} {row['r']:>9.5f} {row['map50']:>9.5f} {row['map95']:>10.5f}"
            f" {fmt(row['box'])} {fmt(row['obj'])} {fmt(row['cls'])}"
        )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Formatted metrics table saved to: {out_path.as_posix()}")


if __name__ == "__main__":
    main()
