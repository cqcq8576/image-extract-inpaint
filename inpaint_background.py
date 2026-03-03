#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import argparse
import numpy as np
import cv2


def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def load_bgr(path: str):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"无法读取图片: {path}")
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return img[:, :, :3].copy()
    return img


def build_hole_mask_from_meta(elements_dir: str, meta_path: str, H: int, W: int):
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    hole = np.zeros((H, W), dtype=np.uint8)

    for e in meta.get("elements", []):
        fn = e["file"]
        x0, y0, x1, y1 = e["bbox"]
        fp = os.path.join(elements_dir, fn)

        rgba = cv2.imread(fp, cv2.IMREAD_UNCHANGED)
        if rgba is None or rgba.ndim != 3 or rgba.shape[2] != 4:
            continue

        a = rgba[:, :, 3]
        a = (a > 0).astype(np.uint8) * 255

        # 尺寸 sanity check：应当与 bbox 尺寸一致
        bh, bw = (y1 - y0), (x1 - x0)
        if a.shape[0] != bh or a.shape[1] != bw:
            # 若不一致，做一次最近邻缩放以容错（最好还是保证导出一致）
            a = cv2.resize(a, (bw, bh), interpolation=cv2.INTER_NEAREST)

        hole[y0:y1, x0:x1] = cv2.bitwise_or(hole[y0:y1, x0:x1], a)

    return hole


def inpaint_opencv(bgr, hole_mask, radius=3, method="telea"):
    if method == "telea":
        flag = cv2.INPAINT_TELEA
    else:
        flag = cv2.INPAINT_NS
    return cv2.inpaint(bgr, hole_mask, inpaintRadius=radius, flags=flag)


def main():
    p = argparse.ArgumentParser(description="背景修复（读取 meta.json + 元素alpha 叠洞 + OpenCV inpaint）")
    p.add_argument("--image", required=True, help="原图路径")
    p.add_argument("--elements-dir", required=True, help="元素输出目录，如 elements/")
    p.add_argument("--meta", required=True, help="meta.json 路径，如 elements/meta.json")
    p.add_argument("--out", default="background_filled.png", help="输出背景图路径")

    p.add_argument("--dilate", type=int, default=9, help="洞mask膨胀核大小(奇数)，默认9")
    p.add_argument("--dilate-iters", type=int, default=1, help="膨胀次数")
    p.add_argument("--radius", type=int, default=3, help="inpaint 半径（洞大可调大）")
    p.add_argument("--method", choices=["telea", "ns"], default="telea")
    p.add_argument("--save-mask", default="", help="可选：保存洞mask路径")

    args = p.parse_args()

    bgr = load_bgr(args.image)
    H, W = bgr.shape[:2]

    hole = build_hole_mask_from_meta(args.elements_dir, args.meta, H, W)

    if args.dilate > 1 and args.dilate_iters > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (args.dilate, args.dilate))
        hole = cv2.dilate(hole, k, iterations=args.dilate_iters)

    if args.save_mask:
        cv2.imwrite(args.save_mask, hole)

    filled = inpaint_opencv(bgr, hole, radius=args.radius, method=args.method)
    cv2.imwrite(args.out, filled)
    print(f"完成：输出 {args.out}")


if __name__ == "__main__":
    main()