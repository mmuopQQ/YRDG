# YOLOv5 🚀 by Ultralytics, GPL-3.0 license
"""
Loss functions
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.metrics import bbox_iou, box_iou
from utils.torch_utils import de_parallel


def bbox_siou(box1, box2, eps=1e-7):
    # SIoU for xywh boxes, returns element-wise IoU-like quality
    b1_x1, b1_x2 = box1[:, 0] - box1[:, 2] / 2, box1[:, 0] + box1[:, 2] / 2
    b1_y1, b1_y2 = box1[:, 1] - box1[:, 3] / 2, box1[:, 1] + box1[:, 3] / 2
    b2_x1, b2_x2 = box2[:, 0] - box2[:, 2] / 2, box2[:, 0] + box2[:, 2] / 2
    b2_y1, b2_y2 = box2[:, 1] - box2[:, 3] / 2, box2[:, 1] + box2[:, 3] / 2

    inter = (torch.min(b1_x2, b2_x2) - torch.max(b1_x1, b2_x1)).clamp(0) * \
            (torch.min(b1_y2, b2_y2) - torch.max(b1_y1, b2_y1)).clamp(0)
    w1, h1 = b1_x2 - b1_x1, b1_y2 - b1_y1 + eps
    w2, h2 = b2_x2 - b2_x1, b2_y2 - b2_y1 + eps
    union = w1 * h1 + w2 * h2 - inter + eps
    iou = inter / union

    cw = torch.max(b1_x2, b2_x2) - torch.min(b1_x1, b2_x1) + eps
    ch = torch.max(b1_y2, b2_y2) - torch.min(b1_y1, b2_y1) + eps
    s_cw = (b2_x1 + b2_x2 - b1_x1 - b1_x2) * 0.5
    s_ch = (b2_y1 + b2_y2 - b1_y1 - b1_y2) * 0.5

    sigma = torch.sqrt(s_cw ** 2 + s_ch ** 2 + eps)
    sin_alpha_1 = torch.abs(s_cw) / sigma
    sin_alpha_2 = torch.abs(s_ch) / sigma
    threshold = 2 ** 0.5 / 2
    sin_alpha = torch.where(sin_alpha_1 > threshold, sin_alpha_2, sin_alpha_1)
    angle_cost = torch.cos(torch.asin(sin_alpha) * 2 - math.pi / 2)

    rho_x = (s_cw / cw) ** 2
    rho_y = (s_ch / ch) ** 2
    gamma = angle_cost - 2
    distance_cost = 2 - torch.exp(gamma * rho_x) - torch.exp(gamma * rho_y)

    omiga_w = torch.abs(w1 - w2) / torch.max(w1, w2)
    omiga_h = torch.abs(h1 - h2) / torch.max(h1, h2)
    shape_cost = (1 - torch.exp(-omiga_w)) ** 4 + (1 - torch.exp(-omiga_h)) ** 4

    siou = iou - 0.5 * (distance_cost + shape_cost)
    return siou


def xywh_to_xyxy(x):
    y = x.clone()
    y[..., 0] = x[..., 0] - x[..., 2] / 2
    y[..., 1] = x[..., 1] - x[..., 3] / 2
    y[..., 2] = x[..., 0] + x[..., 2] / 2
    y[..., 3] = x[..., 1] + x[..., 3] / 2
    return y


def xyxy_to_xywh(x):
    y = x.clone()
    y[..., 0] = (x[..., 0] + x[..., 2]) / 2
    y[..., 1] = (x[..., 1] + x[..., 3]) / 2
    y[..., 2] = x[..., 2] - x[..., 0]
    y[..., 3] = x[..., 3] - x[..., 1]
    return y


def smooth_BCE(eps=0.1):  # https://github.com/ultralytics/yolov3/issues/238#issuecomment-598028441
    # return positive, negative label smoothing BCE targets
    return 1.0 - 0.5 * eps, 0.5 * eps


class BCEBlurWithLogitsLoss(nn.Module):
    # BCEwithLogitLoss() with reduced missing label effects.
    def __init__(self, alpha=0.05):
        super().__init__()
        self.loss_fcn = nn.BCEWithLogitsLoss(reduction='none')  # must be nn.BCEWithLogitsLoss()
        self.alpha = alpha

    def forward(self, pred, true):
        loss = self.loss_fcn(pred, true)
        pred = torch.sigmoid(pred)  # prob from logits
        dx = pred - true  # reduce only missing label effects
        # dx = (pred - true).abs()  # reduce missing label and false label effects
        alpha_factor = 1 - torch.exp((dx - 1) / (self.alpha + 1e-4))
        loss *= alpha_factor
        return loss.mean()


class FocalLoss(nn.Module):
    # Wraps focal loss around existing loss_fcn(), i.e. criteria = FocalLoss(nn.BCEWithLogitsLoss(), gamma=1.5)
    def __init__(self, loss_fcn, gamma=1.5, alpha=0.25):
        super().__init__()
        self.loss_fcn = loss_fcn  # must be nn.BCEWithLogitsLoss()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = loss_fcn.reduction
        self.loss_fcn.reduction = 'none'  # required to apply FL to each element

    def forward(self, pred, true):
        loss = self.loss_fcn(pred, true)
        # p_t = torch.exp(-loss)
        # loss *= self.alpha * (1.000001 - p_t) ** self.gamma  # non-zero power for gradient stability

        # TF implementation https://github.com/tensorflow/addons/blob/v0.7.1/tensorflow_addons/losses/focal_loss.py
        pred_prob = torch.sigmoid(pred)  # prob from logits
        p_t = true * pred_prob + (1 - true) * (1 - pred_prob)
        alpha_factor = true * self.alpha + (1 - true) * (1 - self.alpha)
        modulating_factor = (1.0 - p_t) ** self.gamma
        loss *= alpha_factor * modulating_factor

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:  # 'none'
            return loss


class QFocalLoss(nn.Module):
    # Wraps Quality focal loss around existing loss_fcn(), i.e. criteria = FocalLoss(nn.BCEWithLogitsLoss(), gamma=1.5)
    def __init__(self, loss_fcn, gamma=1.5, alpha=0.25):
        super().__init__()
        self.loss_fcn = loss_fcn  # must be nn.BCEWithLogitsLoss()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = loss_fcn.reduction
        self.loss_fcn.reduction = 'none'  # required to apply FL to each element

    def forward(self, pred, true):
        loss = self.loss_fcn(pred, true)

        pred_prob = torch.sigmoid(pred)  # prob from logits
        alpha_factor = true * self.alpha + (1 - true) * (1 - self.alpha)
        modulating_factor = torch.abs(true - pred_prob) ** self.gamma
        loss *= alpha_factor * modulating_factor

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:  # 'none'
            return loss


class ComputeLoss:
    # Compute losses
    def __init__(self, model, autobalance=False):
        self.sort_obj_iou = False
        device = next(model.parameters()).device  # get model device
        self.device = device
        h = model.hyp  # hyperparameters

        # Define criteria
        BCEcls = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([h['cls_pw']], device=device))
        BCEobj = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([h['obj_pw']], device=device))

        # Class label smoothing https://arxiv.org/pdf/1902.04103.pdf eqn 3
        self.cp, self.cn = smooth_BCE(eps=h.get('label_smoothing', 0.0))  # positive, negative BCE targets

        # Focal loss
        g = h['fl_gamma']  # focal loss gamma
        if g > 0:
            BCEcls, BCEobj = FocalLoss(BCEcls, g), FocalLoss(BCEobj, g)

        det = de_parallel(model).model[-1]  # Detect() module
        self.BCEcls, self.BCEobj, self.gr, self.hyp, self.autobalance = BCEcls, BCEobj, 1.0, h, autobalance
        self.box_loss_type = h.get('box_loss_type', 'ciou').lower()
        self.anchor_free = bool(getattr(det, 'anchor_free', False))

        if self.anchor_free:
            self.nc = det.nc
            self.nl = det.nl
            self.stride = det.stride.to(device)
            self.reg_max = int(getattr(det, 'reg_max', 16))
            self.proj = torch.arange(self.reg_max + 1, device=device, dtype=torch.float)

            self.use_tal = bool(h.get('use_tal', True))
            self.use_qfl = bool(h.get('use_qfl', True))
            self.use_dfl = bool(h.get('use_dfl', True))
            self.tal_alpha = float(h.get('tal_alpha', 1.0))
            self.tal_beta = float(h.get('tal_beta', 6.0))
            self.tal_topk = int(h.get('tal_topk', 10))

            self.af_box = float(h.get('af_box', h.get('box', 0.05)))
            self.af_cls = float(h.get('af_cls', h.get('cls', 0.5)))
            self.af_obj = float(h.get('af_obj', h.get('obj', 1.0)))
            self.af_dfl = float(h.get('af_dfl', 0.25))

            self.BCEobj = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([h['obj_pw']], device=device))
            if self.use_qfl:
                qfl_base = nn.BCEWithLogitsLoss(reduction='none')
                self.BCEcls = QFocalLoss(qfl_base, gamma=max(float(h.get('fl_gamma', 1.5)), 1.5), alpha=0.25)
            else:
                self.BCEcls = nn.BCEWithLogitsLoss(reduction='none')
        else:
            self.balance = {3: [4.0, 1.0, 0.4]}.get(det.nl, [4.0, 1.0, 0.25, 0.06, 0.02])  # P3-P7
            self.ssi = list(det.stride).index(16) if autobalance else 0  # stride 16 index
            for k in 'na', 'nc', 'nl', 'anchors':
                setattr(self, k, getattr(det, k))

    def __call__(self, p, targets):  # predictions, targets, model
        if self.anchor_free:
            return self._call_anchor_free(p, targets)

        device = targets.device
        lcls, lbox, lobj = torch.zeros(1, device=device), torch.zeros(1, device=device), torch.zeros(1, device=device)
        tcls, tbox, indices, anchors = self.build_targets(p, targets)  # targets

        # Losses
        for i, pi in enumerate(p):  # layer index, layer predictions
            b, a, gj, gi = indices[i]  # image, anchor, gridy, gridx
            tobj = torch.zeros_like(pi[..., 0], device=device)  # target obj

            n = b.shape[0]  # number of targets
            if n:
                ps = pi[b, a, gj, gi]  # prediction subset corresponding to targets

                # Regression
                pxy = ps[:, :2].sigmoid() * 2 - 0.5
                pwh = (ps[:, 2:4].sigmoid() * 2) ** 2 * anchors[i]
                pbox = torch.cat((pxy, pwh), 1)  # predicted box
                if self.box_loss_type == 'siou':
                    iou = bbox_siou(pbox, tbox[i])
                else:
                    iou = bbox_iou(pbox.T, tbox[i], x1y1x2y2=False, CIoU=True)  # iou(prediction, target)
                lbox += (1.0 - iou).mean()  # iou loss

                # Objectness
                score_iou = iou.detach().clamp(0).type(tobj.dtype)
                if self.sort_obj_iou:
                    sort_id = torch.argsort(score_iou)
                    b, a, gj, gi, score_iou = b[sort_id], a[sort_id], gj[sort_id], gi[sort_id], score_iou[sort_id]
                tobj[b, a, gj, gi] = (1.0 - self.gr) + self.gr * score_iou  # iou ratio

                # Classification
                if self.nc > 1:  # cls loss (only if multiple classes)
                    t = torch.full_like(ps[:, 5:], self.cn, device=device)  # targets
                    t[range(n), tcls[i]] = self.cp
                    lcls += self.BCEcls(ps[:, 5:], t)  # BCE

                # Append targets to text file
                # with open('targets.txt', 'a') as file:
                #     [file.write('%11.5g ' * 4 % tuple(x) + '\n') for x in torch.cat((txy[i], twh[i]), 1)]

            obji = self.BCEobj(pi[..., 4], tobj)
            lobj += obji * self.balance[i]  # obj loss
            if self.autobalance:
                self.balance[i] = self.balance[i] * 0.9999 + 0.0001 / obji.detach().item()

        if self.autobalance:
            self.balance = [x / self.balance[self.ssi] for x in self.balance]
        lbox *= self.hyp['box']
        lobj *= self.hyp['obj']
        lcls *= self.hyp['cls']
        bs = tobj.shape[0]  # batch size

        return (lbox + lobj + lcls) * bs, torch.cat((lbox, lobj, lcls)).detach()

    def _flatten_af_preds(self, p):
        bs = p[0].shape[0]
        preds, anchor_points, stride_tensor = [], [], []
        for i, pi in enumerate(p):
            _, _, h, w = pi.shape
            preds.append(pi.permute(0, 2, 3, 1).contiguous().view(bs, -1, pi.shape[1]))

            if torch.__version__ >= '1.10.0':
                yv, xv = torch.meshgrid(torch.arange(h, device=self.device), torch.arange(w, device=self.device), indexing='ij')
            else:
                yv, xv = torch.meshgrid(torch.arange(h, device=self.device), torch.arange(w, device=self.device))
            points = torch.stack((xv, yv), dim=-1).view(-1, 2).float() + 0.5
            anchor_points.append(points * self.stride[i])
            stride_tensor.append(torch.full((h * w, 1), self.stride[i], device=self.device))

        return torch.cat(preds, dim=1), torch.cat(anchor_points, dim=0), torch.cat(stride_tensor, dim=0)

    def _decode_af_boxes(self, pred_dist, anchor_points, stride_tensor):
        bs, n, _ = pred_dist.shape
        pred = pred_dist.view(bs, n, 4, self.reg_max + 1)
        pred = pred.softmax(-1)
        dist = (pred * self.proj.view(1, 1, 1, -1)).sum(-1)
        dist = dist * stride_tensor.view(1, n, 1)

        x1 = anchor_points[:, 0].view(1, n) - dist[..., 0]
        y1 = anchor_points[:, 1].view(1, n) - dist[..., 1]
        x2 = anchor_points[:, 0].view(1, n) + dist[..., 2]
        y2 = anchor_points[:, 1].view(1, n) + dist[..., 3]
        return torch.stack((x1, y1, x2, y2), dim=-1)

    def _assign_single(self, pred_scores, pred_bboxes, anchor_points, gt_labels, gt_bboxes):
        n_anchors = pred_scores.shape[0]
        target_labels = torch.full((n_anchors,), self.nc, dtype=torch.long, device=self.device)
        target_bboxes = torch.zeros((n_anchors, 4), device=self.device)
        target_scores = torch.zeros((n_anchors, self.nc), device=self.device)
        fg_mask = torch.zeros((n_anchors,), dtype=torch.bool, device=self.device)

        if gt_bboxes.numel() == 0:
            return target_labels, target_bboxes, target_scores, fg_mask

        m = gt_bboxes.shape[0]
        lt = anchor_points[None, :, :] - gt_bboxes[:, None, :2]
        rb = gt_bboxes[:, None, 2:] - anchor_points[None, :, :]
        is_in_gts = torch.min(torch.cat((lt, rb), dim=-1), dim=-1).values > 0

        ious = box_iou(pred_bboxes, gt_bboxes).T.clamp(0)  # [m, n]
        cls_scores = pred_scores[:, gt_labels].T.clamp(0, 1)  # [m, n]
        if self.use_tal:
            align_metric = (cls_scores ** self.tal_alpha) * (ious ** self.tal_beta)
        else:
            align_metric = ious
        align_metric = align_metric * is_in_gts.float()

        topk = min(max(self.tal_topk, 1), n_anchors)
        topk_vals, topk_idx = torch.topk(align_metric, topk, dim=1)
        valid = topk_vals > 0
        candidate_mask = torch.zeros((m, n_anchors), dtype=torch.bool, device=self.device)
        for gi in range(m):
            if valid[gi].any():
                candidate_mask[gi, topk_idx[gi][valid[gi]]] = True

        if not candidate_mask.any():
            fallback = ious * is_in_gts.float()
            best_iou, best_gt = fallback.max(dim=0)
            fg_mask = best_iou > 0
            if fg_mask.any():
                target_labels[fg_mask] = gt_labels[best_gt[fg_mask]]
                target_bboxes[fg_mask] = gt_bboxes[best_gt[fg_mask]]
                target_scores[fg_mask, target_labels[fg_mask]] = best_iou[fg_mask]
            return target_labels, target_bboxes, target_scores, fg_mask

        matched = candidate_mask.sum(dim=0)
        if (matched > 1).any():
            multi_idx = torch.where(matched > 1)[0]
            _, best_gt = ious[:, multi_idx].max(dim=0)
            candidate_mask[:, multi_idx] = False
            candidate_mask[best_gt, multi_idx] = True

        fg_mask = candidate_mask.any(dim=0)
        if fg_mask.any():
            assigned_gt = candidate_mask[:, fg_mask].float().argmax(dim=0)
            assigned_labels = gt_labels[assigned_gt]
            target_labels[fg_mask] = assigned_labels
            target_bboxes[fg_mask] = gt_bboxes[assigned_gt]
            assigned_ious = ious[assigned_gt, torch.where(fg_mask)[0]].clamp(min=0)
            target_scores[fg_mask, assigned_labels] = assigned_ious

        return target_labels, target_bboxes, target_scores, fg_mask

    def _dfl_loss(self, pred_dist, target):
        target = target.clamp(min=0, max=self.reg_max - 1e-3)
        tl = target.long()
        tr = (tl + 1).clamp(max=self.reg_max)
        wl = tr.float() - target
        wr = target - tl.float()

        pred = pred_dist.view(-1, self.reg_max + 1)
        loss_l = F.cross_entropy(pred, tl.view(-1), reduction='none')
        loss_r = F.cross_entropy(pred, tr.view(-1), reduction='none')
        loss = loss_l * wl.view(-1) + loss_r * wr.view(-1)
        return loss.mean()

    def _call_anchor_free(self, p, targets):
        device = targets.device
        lcls = torch.zeros(1, device=device)
        lbox = torch.zeros(1, device=device)
        lobj = torch.zeros(1, device=device)
        ldfl = torch.zeros(1, device=device)

        preds, anchor_points, stride_tensor = self._flatten_af_preds(p)
        bs, n, _ = preds.shape
        reg_dim = 4 * (self.reg_max + 1)

        pred_dist = preds[:, :, :reg_dim]
        pred_obj = preds[:, :, reg_dim:reg_dim + 1]
        pred_cls = preds[:, :, reg_dim + 1:]

        with torch.no_grad():
            pred_scores = (pred_cls.sigmoid() * pred_obj.sigmoid())
            pred_bboxes_detached = self._decode_af_boxes(pred_dist.detach(), anchor_points, stride_tensor)

        img_h = p[0].shape[2] * float(self.stride[0])
        img_w = p[0].shape[3] * float(self.stride[0])

        target_bboxes = torch.zeros((bs, n, 4), device=device)
        target_scores = torch.zeros((bs, n, self.nc), device=device)
        fg_mask = torch.zeros((bs, n), dtype=torch.bool, device=device)

        for bi in range(bs):
            m = targets[:, 0] == bi
            if m.any():
                gt = targets[m]
                gt_labels = gt[:, 1].long()
                gt_xywh = gt[:, 2:6].clone()
                gt_xywh[:, [0, 2]] *= img_w
                gt_xywh[:, [1, 3]] *= img_h
                gt_bboxes = xywh_to_xyxy(gt_xywh)
            else:
                gt_labels = torch.zeros((0,), dtype=torch.long, device=device)
                gt_bboxes = torch.zeros((0, 4), device=device)

            _, tbox, tscores, fg = self._assign_single(
                pred_scores[bi].detach(),
                pred_bboxes_detached[bi],
                anchor_points,
                gt_labels,
                gt_bboxes,
            )
            target_bboxes[bi] = tbox
            target_scores[bi] = tscores
            fg_mask[bi] = fg

        lcls += self.BCEcls(pred_cls, target_scores).mean()
        obj_target = target_scores.max(-1, keepdim=True)[0]
        lobj += self.BCEobj(pred_obj, obj_target).mean()

        if fg_mask.any():
            pred_bboxes = self._decode_af_boxes(pred_dist, anchor_points, stride_tensor)
            pred_pos = pred_bboxes[fg_mask]
            target_pos = target_bboxes[fg_mask]

            if self.box_loss_type == 'siou':
                iou = bbox_siou(xyxy_to_xywh(pred_pos), xyxy_to_xywh(target_pos))
            else:
                iou = bbox_iou(pred_pos.T, target_pos, x1y1x2y2=True, CIoU=True)
            lbox += (1.0 - iou).mean()

            if self.use_dfl and self.reg_max > 0:
                pred_dist_view = pred_dist.view(bs, n, 4, self.reg_max + 1)
                pred_dist_pos = pred_dist_view[fg_mask]

                points_pos = anchor_points.view(1, n, 2).expand(bs, -1, -1)[fg_mask]
                stride_pos = stride_tensor.view(1, n, 1).expand(bs, -1, -1)[fg_mask]
                target_ltrb = torch.cat((points_pos - target_pos[:, :2], target_pos[:, 2:] - points_pos), dim=-1)
                target_ltrb = target_ltrb / stride_pos
                ldfl += self._dfl_loss(pred_dist_pos, target_ltrb)

        lbox *= self.af_box
        lcls *= self.af_cls
        lobj *= self.af_obj
        ldfl *= self.af_dfl
        bs = preds.shape[0]
        total_loss = (lbox + lobj + lcls + ldfl) * bs

        return total_loss, torch.cat((lbox, lobj + ldfl, lcls)).detach()

    def build_targets(self, p, targets):
        # Build targets for compute_loss(), input targets(image,class,x,y,w,h)
        na, nt = self.na, targets.shape[0]  # number of anchors, targets
        tcls, tbox, indices, anch = [], [], [], []
        gain = torch.ones(7, device=targets.device)  # normalized to gridspace gain
        ai = torch.arange(na, device=targets.device).float().view(na, 1).repeat(1, nt)  # same as .repeat_interleave(nt)
        targets = torch.cat((targets.repeat(na, 1, 1), ai[:, :, None]), 2)  # append anchor indices

        g = 0.5  # bias
        off = torch.tensor([[0, 0],
                            [1, 0], [0, 1], [-1, 0], [0, -1],  # j,k,l,m
                            # [1, 1], [1, -1], [-1, 1], [-1, -1],  # jk,jm,lk,lm
                            ], device=targets.device).float() * g  # offsets

        for i in range(self.nl):
            anchors = self.anchors[i]
            gain[2:6] = torch.tensor(p[i].shape)[[3, 2, 3, 2]]  # xyxy gain

            # Match targets to anchors
            t = targets * gain
            if nt:
                # Matches
                r = t[:, :, 4:6] / anchors[:, None]  # wh ratio
                j = torch.max(r, 1 / r).max(2)[0] < self.hyp['anchor_t']  # compare
                # j = wh_iou(anchors, t[:, 4:6]) > model.hyp['iou_t']  # iou(3,n)=wh_iou(anchors(3,2), gwh(n,2))
                t = t[j]  # filter

                # Offsets
                gxy = t[:, 2:4]  # grid xy
                gxi = gain[[2, 3]] - gxy  # inverse
                j, k = ((gxy % 1 < g) & (gxy > 1)).T
                l, m = ((gxi % 1 < g) & (gxi > 1)).T
                j = torch.stack((torch.ones_like(j), j, k, l, m))
                t = t.repeat((5, 1, 1))[j]
                offsets = (torch.zeros_like(gxy)[None] + off[:, None])[j]
            else:
                t = targets[0]
                offsets = 0

            # Define
            b, c = t[:, :2].long().T  # image, class
            gxy = t[:, 2:4]  # grid xy
            gwh = t[:, 4:6]  # grid wh
            gij = (gxy - offsets).long()
            gi, gj = gij.T  # grid xy indices

            # Append
            a = t[:, 6].long()  # anchor indices
            # indices.append((b, a, gj.clamp_(0, gain[3] - 1), gi.clamp_(0, gain[2] - 1)))  # image, anchor, grid indices
            anchors, shape = self.anchors[i], p[i].shape
            gain[2:6] = torch.tensor(shape, device=self.device)[[3, 2, 3, 2]]

            # ...
            gij = (gxy - offsets).long()
            gi, gj = gij.T

            indices.append((b, a, gj.clamp_(0, shape[2] - 1), gi.clamp_(0, shape[3] - 1)))
            tbox.append(torch.cat((gxy - gij, gwh), 1))  # box
            anch.append(anchors[a])  # anchors
            tcls.append(c)  # class

        return tcls, tbox, indices, anch
