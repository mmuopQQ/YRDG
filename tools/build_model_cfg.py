#!/usr/bin/env python3
import argparse
import copy
from pathlib import Path

import yaml


def str2bool_int(x):
    if isinstance(x, int):
        return 1 if x else 0
    x = str(x).strip().lower()
    return 1 if x in {"1", "true", "yes", "y", "on"} else 0


def _append_layer(head, layer, base_idx=10):
    head.append(layer)
    return base_idx + len(head) - 1


def make_backbone():
    return [
        [-1, 1, "Conv", [32, 6, 2, 2]],
        [-1, 1, "ODConv_3rd", [128, 3, 2, 2]],
        [-1, 1, "C3", [64]],
        [-1, 1, "Conv", [128, 3, 2]],
        [-1, 2, "C3", [128]],
        [-1, 1, "Conv", [256, 3, 2]],
        [-1, 1, "ConvNextBlock", [256, 256, 9, 7]],
        [-1, 1, "Conv", [512, 3, 2]],
        [-1, 1, "C3", [512]],
        [-1, 1, "SPPF", [512, 5]],
    ]


def _detect_layer(indices, detect_module, reg_max):
    if detect_module == "DetectAF":
        return [indices, 1, detect_module, ["nc", reg_max]]
    return [indices, 1, detect_module, ["nc", "anchors"]]


def make_head(
    p2_head,
    wbifpn,
    legacy_bifpn,
    detect_module,
    reg_max,
    wbifpn_depth2=0,
    p2_lite_inject=0,
    c3tr_p5=0,
):
    p5_module = "C3TR" if c3tr_p5 else "C3"

    if not p2_head:
        # 3-scale baseline head with V23 optional upgrades.
        head = []
        i10 = _append_layer(head, [-1, 1, "Conv", [256, 1, 1]])
        _append_layer(head, [-1, 1, "nn.Upsample", [None, 2, "nearest"]])
        _append_layer(head, [[-1, 6], 1, "Concat", [1]])
        _append_layer(head, [-1, 1, "C3", [256, False]])

        p4_lateral = _append_layer(head, [-1, 1, "Conv", [128, 1, 1]])
        _append_layer(head, [-1, 1, "nn.Upsample", [None, 2, "nearest"]])
        _append_layer(head, [[-1, 4], 1, "Concat", [1]])
        p3_out = _append_layer(head, [-1, 1, "C3", [128, False]])

        if p2_lite_inject:
            # Lightweight P2 injection: only fuse P2 feature into P3 path.
            _append_layer(head, [2, 1, "Conv", [128, 3, 2]])
            p3_out = _append_layer(head, [[-1, p3_out], 1, "WeightedFeatureFusion", [128]])

        _append_layer(head, [-1, 1, "Conv", [128, 3, 2]])
        if wbifpn:
            _append_layer(head, [[-1, p4_lateral, 6], 1, "WeightedFeatureFusion", [256]])
        elif legacy_bifpn:
            _append_layer(head, [[-1, p4_lateral, 6], 1, "Concat", [1]])
        else:
            _append_layer(head, [[-1, p4_lateral], 1, "Concat", [1]])
        p4_out = _append_layer(head, [-1, 1, "C3", [256, False]])

        if wbifpn and wbifpn_depth2:
            _append_layer(head, [[-1, p4_lateral, 6], 1, "WeightedFeatureFusion", [256]])
            p4_out = _append_layer(head, [-1, 1, "C3", [256, False]])

        _append_layer(head, [-1, 1, "Conv", [256, 3, 2]])
        if wbifpn and wbifpn_depth2:
            _append_layer(head, [[-1, i10], 1, "WeightedFeatureFusion", [512]])
        else:
            _append_layer(head, [[-1, i10], 1, "Concat", [1]])
        p5_out = _append_layer(head, [-1, 1, p5_module, [512, False]])

        _append_layer(head, _detect_layer([p3_out, p4_out, p5_out], detect_module, reg_max))
    else:
        # P2 branch + optional weighted BiFPN-Lite fusion on P4 stage.
        p4_fusion = [[-1, 14, 6], 1, "WeightedFeatureFusion", [256]] if wbifpn else (
            [[-1, 14, 6], 1, "Concat", [1]] if legacy_bifpn else [[-1, 14], 1, "Concat", [1]]
        )
        p5_fusion = [[-1, 10], 1, "WeightedFeatureFusion", [512]] if (wbifpn and wbifpn_depth2) else [[-1, 10], 1, "Concat", [1]]
        head = [
            [-1, 1, "Conv", [256, 1, 1]],
            [-1, 1, "nn.Upsample", [None, 2, "nearest"]],
            [[-1, 6], 1, "Concat", [1]],
            [-1, 1, "C3", [256, False]],

            [-1, 1, "Conv", [128, 1, 1]],
            [-1, 1, "nn.Upsample", [None, 2, "nearest"]],
            [[-1, 4], 1, "Concat", [1]],
            [-1, 1, "C3", [128, False]],

            [-1, 1, "Conv", [64, 1, 1]],
            [-1, 1, "nn.Upsample", [None, 2, "nearest"]],
            [[-1, 2], 1, "Concat", [1]],
            [-1, 1, "C3", [64, False]],

            [-1, 1, "Conv", [64, 3, 2]],
            [[-1, 18], 1, "Concat", [1]],
            [-1, 1, "C3", [128, False]],

            [-1, 1, "Conv", [128, 3, 2]],
            p4_fusion,
            [-1, 1, "C3", [256, False]],

            [-1, 1, "Conv", [256, 3, 2]],
            p5_fusion,
            [-1, 1, p5_module, [512, False]],

            _detect_layer([21, 24, 27, 30], detect_module, reg_max),
        ]

    return head


def build_anchors(base_anchors, p2_head):
    if not p2_head:
        return base_anchors

    # Add a P2 anchor group for 4-scale detection heads.
    if isinstance(base_anchors, list) and len(base_anchors) == 3:
        return [
            [5, 6, 8, 14, 15, 11],
            base_anchors[0],
            base_anchors[1],
            base_anchors[2],
        ]

    # Fallback to 4 anchors per level if source anchors are missing/unexpected.
    return 4


def apply_attention(layers):
    out = copy.deepcopy(layers)
    for layer in out:
        if layer[2] == "C3":
            layer[2] = "C3ECA"
    return out


def _first_int(args):
    if not isinstance(args, list) or not args:
        return None
    try:
        return int(args[0])
    except Exception:
        return None


def apply_selective_attention(backbone, head, high_only=False):
    out_backbone = copy.deepcopy(backbone)
    out_head = copy.deepcopy(head)
    for layer in out_head:
        if layer[2] != "C3":
            continue
        if high_only:
            out_ch = _first_int(layer[3])
            if out_ch is None or out_ch < 256:
                continue
        layer[2] = "C3ECA"
    return out_backbone, out_head


def apply_repconv(layers):
    out = copy.deepcopy(layers)
    for layer in out:
        module = layer[2]
        args = layer[3]
        if module == "Conv" and len(args) >= 2 and args[1] == 3:
            layer[2] = "RepConv"
    return out


def materialize_detect_args(model_dict, detect_module, reg_max):
    # Keep parser-compatible symbolic fields for detect arguments.
    detect_layer = model_dict["head"][-1]
    if detect_module == "DetectAF":
        detect_layer[3] = ["nc", int(reg_max)]
    else:
        detect_layer[3] = ["nc", "anchors"]


def pick_flag(primary, fallback):
    if primary is not None:
        return str2bool_int(primary)
    if fallback is None:
        return 0
    return str2bool_int(fallback)


def main():
    parser = argparse.ArgumentParser(description="Build generated model/hyp configs for one ablation experiment.")
    parser.add_argument("--base", type=str, default="configs/model/baseline.yaml")
    parser.add_argument("--hyp-base", type=str, default="data/hyps/hyp.scratch-low.yaml")
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--hyp-out", type=str, required=True)

    # V2.2 module switches
    parser.add_argument("--p2_head", type=str, default="0")
    parser.add_argument("--wbifpn", type=str, default=None)
    parser.add_argument("--af_head", type=str, default=None)
    parser.add_argument("--tal_assign", type=str, default=None)
    parser.add_argument("--dfl_qfl", type=str, default=None)
    parser.add_argument("--selective_attention", type=str, default=None)

    # V23 structure switches
    parser.add_argument("--wbifpn_depth2", type=str, default="0")
    parser.add_argument("--p2_lite_inject", type=str, default="0")
    parser.add_argument("--c3tr_p5", type=str, default="0")
    parser.add_argument("--repconv_neck", type=str, default="0")
    parser.add_argument("--attn_high_only", type=str, default="0")

    # Legacy switches kept for backward compatibility.
    parser.add_argument("--bifpn", type=str, default="0")
    parser.add_argument("--decoupled_head", type=str, default="0")
    parser.add_argument("--attention", type=str, default="0")
    parser.add_argument("--iou_loss", type=str, default="0")
    parser.add_argument("--repconv", type=str, default="0")

    parser.add_argument("--reg-max", type=int, default=16)
    parser.add_argument("--tal-alpha", type=float, default=1.0)
    parser.add_argument("--tal-beta", type=float, default=6.0)
    parser.add_argument("--tal-topk", type=int, default=10)

    args = parser.parse_args()

    wbifpn = pick_flag(args.wbifpn, args.bifpn)
    af_head = pick_flag(args.af_head, args.decoupled_head)
    tal_assign = pick_flag(args.tal_assign, None)
    dfl_qfl = pick_flag(args.dfl_qfl, None)
    selective_attention = pick_flag(args.selective_attention, args.attention)

    # If TAL/DFL are not explicitly set, follow AF head by default.
    if args.tal_assign is None:
        tal_assign = af_head
    if args.dfl_qfl is None:
        dfl_qfl = af_head

    flags = {
        "p2_head": str2bool_int(args.p2_head),
        "wbifpn": wbifpn,
        "af_head": af_head,
        "tal_assign": tal_assign,
        "dfl_qfl": dfl_qfl,
        "selective_attention": selective_attention,
        "wbifpn_depth2": str2bool_int(args.wbifpn_depth2),
        "p2_lite_inject": str2bool_int(args.p2_lite_inject),
        "c3tr_p5": str2bool_int(args.c3tr_p5),
        "repconv_neck": str2bool_int(args.repconv_neck),
        "attn_high_only": str2bool_int(args.attn_high_only),

        # Legacy compatibility fields for old tooling.
        "bifpn": str2bool_int(args.bifpn),
        "decoupled_head": str2bool_int(args.decoupled_head),
        "attention": str2bool_int(args.attention),
        "iou_loss": str2bool_int(args.iou_loss),
        "repconv": str2bool_int(args.repconv),
    }

    with open(args.base, encoding="utf-8") as f:
        base = yaml.safe_load(f)

    model_cfg = {
        "nc": int(base.get("nc", 1)),
        "ch": int(base.get("ch", 3)),
        "depth_multiple": float(base.get("depth_multiple", 1.0)),
        "width_multiple": float(base.get("width_multiple", 1.0)),
        "anchors": build_anchors(base.get("anchors"), flags["p2_head"]),
    }

    detect_module = "DetectAF" if flags["af_head"] else ("DetectDecoupled" if flags["decoupled_head"] else "Detect")
    reg_max = int(args.reg_max)
    backbone = make_backbone()
    head = make_head(
        flags["p2_head"],
        flags["wbifpn"],
        flags["bifpn"],
        detect_module,
        reg_max,
        wbifpn_depth2=flags["wbifpn_depth2"],
        p2_lite_inject=flags["p2_lite_inject"],
        c3tr_p5=flags["c3tr_p5"],
    )

    if flags["attention"]:
        backbone = apply_attention(backbone)
        head = apply_attention(head)

    if flags["selective_attention"]:
        backbone, head = apply_selective_attention(backbone, head, high_only=False)
    elif flags["attn_high_only"]:
        backbone, head = apply_selective_attention(backbone, head, high_only=True)

    if flags["repconv"]:
        backbone = apply_repconv(backbone)
        head = apply_repconv(head)
    elif flags["repconv_neck"]:
        head = apply_repconv(head)

    model_cfg["backbone"] = backbone
    model_cfg["head"] = head
    model_cfg["reg_max"] = reg_max if detect_module == "DetectAF" else 0
    model_cfg["anchor_free"] = bool(flags["af_head"])
    model_cfg["ablation_modules"] = flags
    materialize_detect_args(model_cfg, detect_module, reg_max)

    out_model = Path(args.out)
    out_model.parent.mkdir(parents=True, exist_ok=True)
    with out_model.open("w", encoding="utf-8") as f:
        yaml.safe_dump(model_cfg, f, sort_keys=False)

    with open(args.hyp_base, encoding="utf-8") as f:
        hyp_cfg = yaml.safe_load(f)
    hyp_cfg = hyp_cfg or {}
    hyp_cfg["box_loss_type"] = "siou" if flags["iou_loss"] else "ciou"
    hyp_cfg["use_tal"] = bool(flags["af_head"] and flags["tal_assign"])
    hyp_cfg["use_qfl"] = bool(flags["af_head"] and flags["dfl_qfl"])
    hyp_cfg["use_dfl"] = bool(flags["af_head"] and flags["dfl_qfl"])
    hyp_cfg["tal_alpha"] = float(args.tal_alpha)
    hyp_cfg["tal_beta"] = float(args.tal_beta)
    hyp_cfg["tal_topk"] = int(args.tal_topk)
    hyp_cfg["reg_max"] = reg_max
    hyp_cfg.setdefault("af_box", 2.0)
    hyp_cfg.setdefault("af_cls", 1.0)
    hyp_cfg.setdefault("af_obj", 1.0)
    hyp_cfg.setdefault("af_dfl", 0.25)
    hyp_cfg["ablation_modules"] = flags

    out_hyp = Path(args.hyp_out)
    out_hyp.parent.mkdir(parents=True, exist_ok=True)
    with out_hyp.open("w", encoding="utf-8") as f:
        yaml.safe_dump(hyp_cfg, f, sort_keys=False)

    print(f"Generated model cfg: {out_model.as_posix()}")
    print(f"Generated hyp cfg: {out_hyp.as_posix()}")


if __name__ == "__main__":
    main()
