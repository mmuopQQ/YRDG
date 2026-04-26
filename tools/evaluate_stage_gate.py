#!/usr/bin/env python3
import argparse
import csv
import json
from pathlib import Path


def _to_float(x, default=0.0):
    try:
        return float(x)
    except Exception:
        return default


def parse_csv_list(text):
    out = []
    for x in str(text).split(","):
        x = x.strip()
        if x:
            out.append(x)
    return list(dict.fromkeys(out))


def load_rows(path):
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def score_row(row, w_map95, w_map50, w_recall):
    return (
        w_map95 * _to_float(row.get("map50_95", ""), 0.0)
        + w_map50 * _to_float(row.get("map50", ""), 0.0)
        + w_recall * _to_float(row.get("recall", ""), 0.0)
    )


def filter_success(rows, min_success_seeds):
    out = []
    for r in rows:
        if r.get("status") != "success":
            continue
        n_ok = int(_to_float(r.get("n_success_seeds", "0"), 0))
        if n_ok < min_success_seeds:
            continue
        out.append(r)
    return out


def pick_best(rows, w_map95, w_map50, w_recall):
    if not rows:
        return None
    return max(rows, key=lambda r: score_row(r, w_map95, w_map50, w_recall))


def main():
    parser = argparse.ArgumentParser(description="Evaluate staged ablation promotion gate.")
    parser.add_argument("--summary", type=str, required=True, help="candidate aggregated summary csv")
    parser.add_argument("--reference-summary", type=str, default="", help="reference aggregated summary csv")
    parser.add_argument("--reference-exps", type=str, default="baseline,exp_p2_attn")
    parser.add_argument("--exclude-references", action="store_true", help="exclude reference experiments from candidate pool")
    parser.add_argument("--min-delta", type=float, default=0.0, help="required score improvement over reference")
    parser.add_argument("--min-abs-score", type=float, default=-1.0, help="optional absolute score threshold")
    parser.add_argument("--min-success-seeds", type=int, default=1, help="minimum successful seeds for candidate/reference rows")
    parser.add_argument("--w-map95", type=float, default=1.0)
    parser.add_argument("--w-map50", type=float, default=0.0)
    parser.add_argument("--w-recall", type=float, default=0.0)
    parser.add_argument("--label", type=str, default="stage")
    parser.add_argument("--out-json", type=str, default="")
    args = parser.parse_args()

    ref_summary = args.reference_summary or args.summary
    refs = set(parse_csv_list(args.reference_exps))

    cand_rows = filter_success(load_rows(args.summary), args.min_success_seeds)
    ref_rows_all = filter_success(load_rows(ref_summary), args.min_success_seeds)
    ref_rows = [r for r in ref_rows_all if r.get("exp_name") in refs]

    if args.exclude_references:
        cand_rows = [r for r in cand_rows if r.get("exp_name") not in refs]

    payload = {
        "label": args.label,
        "summary": args.summary,
        "reference_summary": ref_summary,
        "reference_exps": sorted(refs),
        "weights": {
            "map50_95": args.w_map95,
            "map50": args.w_map50,
            "recall": args.w_recall,
        },
        "min_delta": args.min_delta,
        "min_abs_score": args.min_abs_score,
        "min_success_seeds": args.min_success_seeds,
        "pass": False,
        "reason": "",
    }

    if not ref_rows:
        payload["reason"] = "No successful reference experiments found."
        print(f"[GATE:{args.label}] FAIL: {payload['reason']}")
        if args.out_json:
            Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        raise SystemExit(2)

    if not cand_rows:
        payload["reason"] = "No successful candidate experiments found."
        print(f"[GATE:{args.label}] FAIL: {payload['reason']}")
        if args.out_json:
            Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        raise SystemExit(2)

    best_ref = pick_best(ref_rows, args.w_map95, args.w_map50, args.w_recall)
    best_cand = pick_best(cand_rows, args.w_map95, args.w_map50, args.w_recall)

    ref_score = score_row(best_ref, args.w_map95, args.w_map50, args.w_recall)
    cand_score = score_row(best_cand, args.w_map95, args.w_map50, args.w_recall)
    delta = cand_score - ref_score

    payload["best_reference"] = {
        "exp_name": best_ref.get("exp_name"),
        "score": ref_score,
        "map50_95": _to_float(best_ref.get("map50_95", ""), 0.0),
        "map50": _to_float(best_ref.get("map50", ""), 0.0),
        "recall": _to_float(best_ref.get("recall", ""), 0.0),
    }
    payload["best_candidate"] = {
        "exp_name": best_cand.get("exp_name"),
        "score": cand_score,
        "map50_95": _to_float(best_cand.get("map50_95", ""), 0.0),
        "map50": _to_float(best_cand.get("map50", ""), 0.0),
        "recall": _to_float(best_cand.get("recall", ""), 0.0),
    }
    payload["delta"] = delta

    pass_delta = delta >= args.min_delta
    pass_abs = True if args.min_abs_score < 0 else cand_score >= args.min_abs_score
    payload["pass"] = bool(pass_delta and pass_abs)

    if payload["pass"]:
        payload["reason"] = "Gate passed."
        print(
            f"[GATE:{args.label}] PASS: cand={best_cand.get('exp_name')} score={cand_score:.6f}, "
            f"ref={best_ref.get('exp_name')} score={ref_score:.6f}, delta={delta:.6f}"
        )
        code = 0
    else:
        reasons = []
        if not pass_delta:
            reasons.append(f"delta {delta:.6f} < min_delta {args.min_delta:.6f}")
        if not pass_abs:
            reasons.append(f"cand_score {cand_score:.6f} < min_abs_score {args.min_abs_score:.6f}")
        payload["reason"] = "; ".join(reasons) if reasons else "Gate failed."
        print(
            f"[GATE:{args.label}] FAIL: cand={best_cand.get('exp_name')} score={cand_score:.6f}, "
            f"ref={best_ref.get('exp_name')} score={ref_score:.6f}, delta={delta:.6f}; {payload['reason']}"
        )
        code = 2

    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    raise SystemExit(code)


if __name__ == "__main__":
    main()
