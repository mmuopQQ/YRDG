#!/usr/bin/env python3
import argparse
import json
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Export final best combo config and readable summary.")
    parser.add_argument("--best-json", type=str, default="outputs/ablation/best_combo.json")
    parser.add_argument("--generated-model-dir", type=str, default="configs/model/generated")
    parser.add_argument("--generated-hyp-dir", type=str, default="configs/hyp/generated")
    parser.add_argument("--out-model", type=str, default="configs/model/final_best_combo.yaml")
    parser.add_argument("--out-hyp", type=str, default="configs/hyp/final_best_combo.yaml")
    parser.add_argument("--out-txt", type=str, default="outputs/ablation/final_best_structure.txt")
    args = parser.parse_args()

    best_path = Path(args.best_json)
    generated_model_dir = Path(args.generated_model_dir)
    generated_hyp_dir = Path(args.generated_hyp_dir)
    out_model = Path(args.out_model)
    out_hyp = Path(args.out_hyp)
    out_txt = Path(args.out_txt)

    out_model.parent.mkdir(parents=True, exist_ok=True)
    out_hyp.parent.mkdir(parents=True, exist_ok=True)
    out_txt.parent.mkdir(parents=True, exist_ok=True)

    payload = json.loads(best_path.read_text(encoding="utf-8"))
    exp_name = payload.get("exp_name")
    if not exp_name:
        out_txt.write_text("No best experiment available.\n", encoding="utf-8")
        print("No best experiment available, skip export.")
        return

    src_model = generated_model_dir / f"{exp_name}.yaml"
    src_hyp = generated_hyp_dir / f"{exp_name}.yaml"

    if src_model.exists():
        shutil.copyfile(src_model, out_model)
    if src_hyp.exists():
        shutil.copyfile(src_hyp, out_hyp)

    lines = [
        f"Best experiment: {exp_name}",
        "",
        "Metrics:",
        f"  mAP@0.5: {payload.get('map50', 0.0):.6f}",
        f"  mAP@0.5:0.95: {payload.get('map50_95', 0.0):.6f}",
        f"  Recall: {payload.get('recall', 0.0):.6f}",
        f"  Precision: {payload.get('precision', 0.0):.6f}",
        f"  Best epoch: {payload.get('best_epoch', 0)}",
        "",
        "Enabled modules:",
    ]

    modules = payload.get("modules", {})
    for key in sorted(modules.keys()):
        lines.append(f"  - {key}: {modules[key]}")

    lines.extend(
        [
            "",
            f"Model config: {out_model.as_posix()}",
            f"Hyp config: {out_hyp.as_posix()}",
        ]
    )

    out_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Exported final model config: {out_model.as_posix()}")
    print(f"Exported final hyp config: {out_hyp.as_posix()}")
    print(f"Exported structure summary: {out_txt.as_posix()}")


if __name__ == "__main__":
    main()
