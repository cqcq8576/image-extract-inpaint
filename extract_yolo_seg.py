#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import argparse
import numpy as np
import cv2

from ultralytics import YOLO


def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def bbox_from_mask(mask: np.ndarray):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()
    return int(x0), int(y0), int(x1 + 1), int(y1 + 1)  # [x0,y0,x1,y1)


def polygon_to_mask(poly_xy: np.ndarray, H: int, W: int):
    if poly_xy is None or len(poly_xy) < 3:
        return None
    pts = np.round(poly_xy).astype(np.int32)
    pts[:, 0] = np.clip(pts[:, 0], 0, W - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, H - 1)

    mask = np.zeros((H, W), dtype=np.uint8)
    cv2.fillPoly(mask, [pts], 255)
    return mask.astype(bool)


def save_rgba_roi(bgr: np.ndarray, mask_bool: np.ndarray, bbox, out_path: str):
    x0, y0, x1, y1 = bbox
    roi_bgr = bgr[y0:y1, x0:x1].copy()
    roi_m = (mask_bool[y0:y1, x0:x1].astype(np.uint8) * 255)

    rgba = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2BGRA)
    rgba[:, :, 3] = roi_m
    cv2.imwrite(out_path, rgba)


def main():
    p = argparse.ArgumentParser(description="用 YOLO-seg 自动分离较大主体（输出 ROI+alpha + meta.json）")
    p.add_argument("image", help="输入图片路径")
    p.add_argument("--out", default="elements_yolo", help="输出目录")
    p.add_argument("--weights", default="yolov8n-seg.pt", help="分割模型权重，如 yolov8n-seg.pt / yolov8s-seg.pt")
    p.add_argument("--conf", type=float, default=0.25, help="置信度阈值")
    p.add_argument("--iou", type=float, default=0.7, help="NMS IoU 阈值")
    p.add_argument("--min-area", type=int, default=0, help="最小像素面积阈值（0=不启用）")
    p.add_argument("--min-area-ratio", type=float, default=0.01, help="最小面积占比阈值（相对整图面积）")
    p.add_argument("--max-instances", type=int, default=0, help="最多保留多少个实例（0=不限制）")
    p.add_argument("--keep-names", default="", help="保留的类别名，逗号分隔，如 'cat,dog,person'")
    p.add_argument("--save-vis", action="store_true", help="保存检测分割可视化图")
    args = p.parse_args()

    ensure_dir(args.out)

    bgr = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"无法读取图片: {args.image}")
    H, W = bgr.shape[:2]
    img_area = H * W

    model = YOLO(args.weights)
    results = model.predict(source=args.image, conf=args.conf, iou=args.iou, verbose=False)
    if not results:
        print("[info] no results")
        return

    r = results[0]
    if r.masks is None or r.boxes is None:
        print("[info] no masks/boxes (请确认使用的是 *-seg 模型权重)")
        return

    polys = r.masks.xy  # list of polygons in original image coords
    boxes = r.boxes
    confs = boxes.conf.cpu().numpy()
    clss = boxes.cls.cpu().numpy().astype(int)
    names = r.names

    keep_set = None
    if args.keep_names.strip():
        keep_set = {s.strip() for s in args.keep_names.split(",") if s.strip()}

    items = []
    for i in range(len(polys)):
        m = polygon_to_mask(polys[i], H, W)
        if m is None:
            continue

        area = int(m.sum())
        if area == 0:
            continue

        if args.min_area and area < args.min_area:
            continue

        if args.min_area_ratio and (area / float(img_area)) < args.min_area_ratio:
            continue

        cls_id = int(clss[i])
        cls_name = names.get(cls_id, str(cls_id))
        if keep_set is not None and cls_name not in keep_set:
            continue

        bb = bbox_from_mask(m)
        if bb is None:
            continue

        items.append({
            "mask": m,
            "bbox": bb,
            "area": area,
            "conf": float(confs[i]),
            "class_id": cls_id,
            "class_name": cls_name,
        })

    if not items:
        print("[info] no items after filtering")
        return

    items.sort(key=lambda d: (d["area"], d["conf"]), reverse=True)
    if args.max_instances and args.max_instances > 0:
        items = items[:args.max_instances]

    meta = {
        "source_image": os.path.basename(args.image),
        "image_size": {"width": int(W), "height": int(H)},
        "elements": []
    }

    for k, it in enumerate(items):
        filename = f"element_{k:04d}.png"
        out_path = os.path.join(args.out, filename)
        save_rgba_roi(bgr, it["mask"], it["bbox"], out_path)

        x0, y0, x1, y1 = it["bbox"]
        meta["elements"].append({
            "file": filename,
            "bbox": [int(x0), int(y0), int(x1), int(y1)],
            "score": it["conf"],
            "area": it["area"],
            "class_id": it["class_id"],
            "class_name": it["class_name"],
        })

    meta_path = os.path.join(args.out, "meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"完成：导出 {len(items)} 个元素到 {args.out}/，并写入 {meta_path}")

    if args.save_vis:
        vis = r.plot()
        cv2.imwrite(os.path.join(args.out, "vis.png"), vis)
        print(f"[info] wrote vis: {os.path.join(args.out, 'vis.png')}")


if __name__ == "__main__":
    main()