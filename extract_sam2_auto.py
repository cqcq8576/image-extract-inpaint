#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import argparse
import numpy as np
import cv2
import torch

from sam2.build_sam import build_sam2
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

def resize_max_side(rgb: np.ndarray, max_side: int):
    """等比例缩放，使长边<=max_side。返回 resized_rgb, scale"""
    if max_side <= 0:
        return rgb, 1.0
    h, w = rgb.shape[:2]
    long_side = max(h, w)
    if long_side <= max_side:
        return rgb, 1.0
    scale = max_side / float(long_side)
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))
    resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, scale


def resize_mask_to_hw(mask_bool: np.ndarray, H: int, W: int):
    """bool mask -> resize 到 (H,W) 的 bool"""
    m = mask_bool.astype(np.uint8) * 255
    m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
    return (m > 0)

def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(bool)
    b = b.astype(bool)
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter) / float(union + 1e-6)


def bbox_from_mask(mask: np.ndarray):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()
    return int(x0), int(y0), int(x1 + 1), int(y1 + 1)  # [x0,y0,x1,y1)


def dedup_by_iou(items, iou_thresh=0.9, keep_top_k=None):
    items = sorted(items, key=lambda d: float(d.get("score", 0.0)), reverse=True)
    kept = []
    for it in items:
        m = it["mask"]
        ok = True
        for jt in kept:
            if mask_iou(m, jt["mask"]) >= iou_thresh:
                ok = False
                break
        if ok:
            kept.append(it)
            if keep_top_k is not None and len(kept) >= keep_top_k:
                break
    return kept


def filter_by_containment(items, contain_thresh=0.95):
    kept = []
    for it in items:
        m = it["mask"].astype(bool)
        area = int(m.sum())
        if area == 0:
            continue
        contained = False
        for jt in kept:
            jm = jt["mask"].astype(bool)
            inter = np.logical_and(m, jm).sum()
            if inter / float(area + 1e-6) >= contain_thresh:
                contained = True
                break
        if not contained:
            kept.append(it)
    return kept


def build_generator(model_cfg: str, checkpoint: str, device: str,
                    points_per_side: int,
                    pred_iou_thresh: float,
                    stability_score_thresh: float,
                    box_nms_thresh: float,
                    min_mask_region_area: int,
                    crop_n_layers: int = 0):
    if device == "cuda" and (not torch.cuda.is_available()):
        print("[warn] device=cuda 但 torch 未检测到 CUDA，将改用 cpu")
        device = "cpu"

    model = build_sam2(model_cfg, checkpoint, device=device)

    generator = SAM2AutomaticMaskGenerator(
        model=model,
        points_per_side=points_per_side,
        pred_iou_thresh=pred_iou_thresh,
        stability_score_thresh=stability_score_thresh,
        box_nms_thresh=box_nms_thresh,
        min_mask_region_area=min_mask_region_area,
        crop_n_layers=crop_n_layers,
    )
    return generator, device


def extract_sam2_auto(
    image_path: str,
    out_dir: str,
    model_cfg: str,
    checkpoint: str,
    device: str = "cuda",
    # generator params
    points_per_side: int = 16,
    pred_iou_thresh: float = 0.90,
    stability_score_thresh: float = 0.93,
    box_nms_thresh: float = 0.7,
    min_mask_region_area: int = 800,
    crop_n_layers: int = 0,
    # postprocess
    min_area: int = 400,
    max_area_ratio: float = 0.8,
    dedup_iou: float = 0.9,
    contain_thresh: float = 0.95,
    keep_top_k: int | None = None,
    # meta
    save_meta_path: str = "",
    max_side: int = 0,
    max_masks: int = 0,
):
    ensure_dir(out_dir)

    bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"无法读取图片: {image_path}")
    rgb0 = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    H, W = rgb0.shape[:2]

    rgb, scale = resize_max_side(rgb0, max_side=max_side)
    Hs, Ws = rgb.shape[:2]
    print(f"[info] image size: {W}x{H}, sam2 input: {Ws}x{Hs}, scale={scale:.4f}")
    max_area = int(H * W * max_area_ratio)
    max_area_scaled = int(Hs * Ws * max_area_ratio)

    generator, device_used = build_generator(
        model_cfg=model_cfg,
        checkpoint=checkpoint,
        device=device,
        points_per_side=points_per_side,
        pred_iou_thresh=pred_iou_thresh,
        stability_score_thresh=stability_score_thresh,
        box_nms_thresh=box_nms_thresh,
        min_mask_region_area=min_mask_region_area,
        crop_n_layers=crop_n_layers,
    )
    print(f"[info] SAM2 generator ready. device={device_used}")

    masks = generator.generate(rgb)
    print("[info] generator.generate done, masks:", len(masks))
    if max_masks and len(masks) > max_masks:
        masks = sorted(masks, key=lambda m: float(m.get("predicted_iou", m.get("score", 0.0))), reverse=True)[:max_masks]
        print(f"[info] max_masks={max_masks} applied, keep:", len(masks))

    items = []
    for m in masks:
        seg = m.get("segmentation", None)
        if seg is None:
            continue
        seg = seg.astype(bool)
        if scale != 1.0:
            seg = resize_mask_to_hw(seg, H, W)

        area = int(seg.sum())
        if area < min_area or area > max_area:
            continue

        score = float(m.get("predicted_iou", m.get("score", 0.0)))
        items.append({
            "mask": seg,
            "score": score,
            "area": area,
            "stability": float(m.get("stability_score", 0.0)),
        })

    if not items:
        print("[info] 没有生成可用的 masks（可能阈值太高或 min_area 太大）")
        return 0

    items = dedup_by_iou(items, iou_thresh=dedup_iou, keep_top_k=keep_top_k)
    items = sorted(items, key=lambda d: d["score"], reverse=True)
    items = filter_by_containment(items, contain_thresh=contain_thresh)

    meta = {
        "source_image": os.path.basename(image_path),
        "image_size": {"width": int(W), "height": int(H)},
        "elements": []
    }

    saved = 0
    for it in items:
        mask = it["mask"]
        bb = bbox_from_mask(mask)
        if bb is None:
            continue
        x0, y0, x1, y1 = bb

        roi_bgr = bgr[y0:y1, x0:x1].copy()
        roi_m = (mask[y0:y1, x0:x1].astype(np.uint8) * 255)

        rgba = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2BGRA)
        rgba[:, :, 3] = roi_m

        filename = f"element_{saved:04d}.png"
        out_path = os.path.join(out_dir, filename)
        cv2.imwrite(out_path, rgba)

        meta["elements"].append({
            "file": filename,
            "bbox": [int(x0), int(y0), int(x1), int(y1)],
            "score": float(it["score"]),
            "area": int(it["area"]),
            "stability": float(it["stability"]),
        })

        saved += 1

    if save_meta_path:
        with open(save_meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        print(f"[info] wrote meta: {save_meta_path}")

    return saved


def main():
    p = argparse.ArgumentParser(description="SAM2 自动分离元素（导出 ROI + meta.json）")
    p.add_argument("image", help="输入图片路径")
    p.add_argument("--out", default="elements", help="输出目录")
    p.add_argument("--device", default="cuda", help="cuda 或 cpu")
    p.add_argument("--max-side", type=int, default=1024, help="SAM2 输入缩放长边上限；0=不缩放（UI建议768~1024）")
    p.add_argument("--max-masks", type=int, default=200, help="generator 输出候选mask上限；0=不限制（UI建议100~300）")

    p.add_argument("--model-cfg", required=True, help="SAM2 配置文件路径（yaml）")
    p.add_argument("--checkpoint", required=True, help="SAM2 权重文件路径（pt/pth）")

    p.add_argument("--points-per-side", type=int, default=16)
    p.add_argument("--pred-iou-thresh", type=float, default=0.90)
    p.add_argument("--stability-score-thresh", type=float, default=0.92)
    p.add_argument("--box-nms-thresh", type=float, default=0.7)
    p.add_argument("--min-mask-region-area", type=int, default=800)
    p.add_argument("--crop-n-layers", type=int, default=0, help="多尺度裁剪层数（UI建议0，自然场景可1）")

    p.add_argument("--min-area", type=int, default=400)
    p.add_argument("--max-area-ratio", type=float, default=0.8)
    p.add_argument("--dedup-iou", type=float, default=0.9)
    p.add_argument("--contain-thresh", type=float, default=0.95)
    p.add_argument("--keep-top-k", type=int, default=0, help="最多保留多少个 mask；0=不限制")

    p.add_argument("--save-meta", default="", help="输出 meta.json 路径（建议 elements/meta.json）")

    args = p.parse_args()
    keep_top_k = None if args.keep_top_k == 0 else int(args.keep_top_k)

    saved = extract_sam2_auto(
        image_path=args.image,
        out_dir=args.out,
        model_cfg=args.model_cfg,
        checkpoint=args.checkpoint,
        device=args.device,
        points_per_side=args.points_per_side,
        pred_iou_thresh=args.pred_iou_thresh,
        stability_score_thresh=args.stability_score_thresh,
        box_nms_thresh=args.box_nms_thresh,
        min_mask_region_area=args.min_mask_region_area,
        crop_n_layers=args.crop_n_layers,
        min_area=args.min_area,
        max_area_ratio=args.max_area_ratio,
        max_side=args.max_side,
        max_masks=args.max_masks,
        dedup_iou=args.dedup_iou,
        contain_thresh=args.contain_thresh,
        keep_top_k=keep_top_k,
        save_meta_path=args.save_meta,
    )
    print(f"完成：导出 {saved} 个元素到 {args.out}/")


if __name__ == "__main__":
    main()