#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import argparse
import numpy as np
import cv2


def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def nms_boxes(boxes, scores=None, iou_thresh=0.3):
    """
    简单 NMS：boxes = [(x,y,w,h), ...]
    """
    if not boxes:
        return []

    b = np.array(boxes, dtype=np.float32)
    x1 = b[:, 0]
    y1 = b[:, 1]
    x2 = b[:, 0] + b[:, 2]
    y2 = b[:, 1] + b[:, 3]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)

    if scores is None:
        scores = areas  # 默认用面积当分数（更大的框优先）
    scores = np.array(scores, dtype=np.float32)

    order = scores.argsort()[::-1]
    keep = []

    while order.size > 0:
        i = order[0]
        keep.append(int(i))

        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)

        inds = np.where(iou <= iou_thresh)[0]
        order = order[inds + 1]

    return [boxes[i] for i in keep]


def find_icon_candidates(bgr, debug_dir=None,
                         canny1=60, canny2=160,
                         morph_kernel=5, morph_iters=2,
                         min_size=60, max_size=260,
                         aspect_tol=0.25,
                         fill_ratio_min=0.25,
                         nms_iou=0.3):
    """
    找图标底板候选框（圆角方块通常接近正方形）
    返回: boxes [(x,y,w,h),...]
    """
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    edges = cv2.Canny(gray, canny1, canny2)

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_kernel, morph_kernel))
    edges2 = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, k, iterations=morph_iters)

    contours, _ = cv2.findContours(edges2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    scores = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 100:  # 太小直接过滤
            continue

        x, y, bw, bh = cv2.boundingRect(cnt)

        # 尺寸过滤（按图分辨率可调）
        if bw < min_size or bh < min_size or bw > max_size or bh > max_size:
            continue

        # 近似正方形
        ar = bw / float(bh)
        if abs(ar - 1.0) > aspect_tol:
            continue

        # 填充度（轮廓面积/外接框面积）
        fill = area / float(bw * bh + 1e-6)
        if fill < fill_ratio_min:
            continue

        boxes.append((x, y, bw, bh))
        scores.append(area)

    boxes = nms_boxes(boxes, scores=scores, iou_thresh=nms_iou)

    if debug_dir:
        ensure_dir(debug_dir)
        vis = bgr.copy()
        for (x, y, bw, bh) in boxes:
            cv2.rectangle(vis, (x, y), (x + bw, y + bh), (0, 255, 0), 2)
        cv2.imwrite(os.path.join(debug_dir, "edges.png"), edges)
        cv2.imwrite(os.path.join(debug_dir, "edges_closed.png"), edges2)
        cv2.imwrite(os.path.join(debug_dir, "candidates.png"), vis)

    return boxes


def grabcut_rgba(bgr, rect, pad=10, iters=5):
    """
    对 rect=(x,y,w,h) 周围区域做 GrabCut，输出裁剪后的 RGBA（背景透明）
    """
    H, W = bgr.shape[:2]
    x, y, w, h = rect

    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(W, x + w + pad)
    y1 = min(H, y + h + pad)

    roi = bgr[y0:y1, x0:x1].copy()

    # GrabCut 需要 mask 与模型
    mask = np.zeros(roi.shape[:2], np.uint8)
    bgdModel = np.zeros((1, 65), np.float64)
    fgdModel = np.zeros((1, 65), np.float64)

    # rect 是相对 roi 的
    rect2 = (pad, pad, max(1, roi.shape[1] - 2 * pad), max(1, roi.shape[0] - 2 * pad))
    rect2 = (
        max(0, rect2[0]),
        max(0, rect2[1]),
        min(roi.shape[1] - rect2[0], rect2[2]),
        min(roi.shape[0] - rect2[1], rect2[3]),
    )

    cv2.grabCut(roi, mask, rect2, bgdModel, fgdModel, iters, mode=cv2.GC_INIT_WITH_RECT)

    # 生成前景 mask：可能前景 + 确定前景
    fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)

    # 稍微平滑 alpha 边缘
    fg = cv2.medianBlur(fg, 5)

    rgba = cv2.cvtColor(roi, cv2.COLOR_BGR2BGRA)
    rgba[:, :, 3] = fg
    return rgba


def extract_ui_elements(image_path, out_dir="elements", debug_dir=None,
                        # candidate params
                        canny1=60, canny2=160,
                        morph_kernel=5, morph_iters=2,
                        min_size=60, max_size=260,
                        aspect_tol=0.25,
                        fill_ratio_min=0.25,
                        nms_iou=0.3,
                        # grabcut params
                        pad=10, grabcut_iters=5,
                        min_alpha_area=1500):
    ensure_dir(out_dir)

    bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"无法读取图片: {image_path}")

    boxes = find_icon_candidates(
        bgr,
        debug_dir=debug_dir,
        canny1=canny1, canny2=canny2,
        morph_kernel=morph_kernel, morph_iters=morph_iters,
        min_size=min_size, max_size=max_size,
        aspect_tol=aspect_tol,
        fill_ratio_min=fill_ratio_min,
        nms_iou=nms_iou
    )

    saved = 0
    for rect in boxes:
        rgba = grabcut_rgba(bgr, rect, pad=pad, iters=grabcut_iters)

        # 过滤掉明显失败/太空的结果
        alpha = rgba[:, :, 3]
        if int((alpha > 0).sum()) < min_alpha_area:
            continue

        out_path = os.path.join(out_dir, f"element_{saved:03d}.png")
        cv2.imwrite(out_path, rgba)
        saved += 1

    if debug_dir:
        print(f"[debug] 候选框数量: {len(boxes)}，成功导出: {saved}")

    return saved


def main():
    p = argparse.ArgumentParser(description="针对手机桌面UI截图的元素分离（检测候选框 + GrabCut）")
    p.add_argument("image", help="输入图片路径（手机界面截图）")
    p.add_argument("--out", default="elements", help="输出目录")
    p.add_argument("--debug", default="", help="调试输出目录（留空则不输出）")

    # 候选框参数
    p.add_argument("--canny1", type=int, default=20)
    p.add_argument("--canny2", type=int, default=45)
    p.add_argument("--morph-kernel", type=int, default=5)
    p.add_argument("--morph-iters", type=int, default=2)
    p.add_argument("--min-size", type=int, default=60)
    p.add_argument("--max-size", type=int, default=260)
    p.add_argument("--aspect-tol", type=float, default=0.25)
    p.add_argument("--fill-ratio-min", type=float, default=0.18)
    p.add_argument("--nms-iou", type=float, default=0.3)

    # GrabCut 参数
    p.add_argument("--pad", type=int, default=10)
    p.add_argument("--grabcut-iters", type=int, default=5)
    p.add_argument("--min-alpha-area", type=int, default=1500)

    args = p.parse_args()

    debug_dir = args.debug.strip() or None
    count = extract_ui_elements(
        args.image,
        out_dir=args.out,
        debug_dir=debug_dir,
        canny1=args.canny1,
        canny2=args.canny2,
        morph_kernel=args.morph_kernel,
        morph_iters=args.morph_iters,
        min_size=args.min_size,
        max_size=args.max_size,
        aspect_tol=args.aspect_tol,
        fill_ratio_min=args.fill_ratio_min,
        nms_iou=args.nms_iou,
        pad=args.pad,
        grabcut_iters=args.grabcut_iters,
        min_alpha_area=args.min_alpha_area,
    )
    print(f"完成：导出 {count} 个元素到: {args.out}")


if __name__ == "__main__":
    main()