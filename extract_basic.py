#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import argparse
import numpy as np
import cv2


def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def build_foreground_mask_from_alpha(img_bgra: np.ndarray, alpha_threshold: int) -> np.ndarray:
    """img_bgra: HxWx4(BGRA). return mask uint8 0/255"""
    a = img_bgra[:, :, 3]
    fg = (a > alpha_threshold).astype(np.uint8) * 255
    return fg


def build_foreground_mask_no_alpha(
    img_bgr: np.ndarray,
    mode: str = "auto",
    white_threshold: int = 245,
    black_threshold: int = 10,
) -> np.ndarray:
    """
    无 alpha 时的基础前景分割（简化版）：
    - white: 认为背景接近白色，前景=非白
    - black: 认为背景接近黑色，前景=非黑
    - auto : 估计四角背景亮度，自动选 white/black
    """
    h, w = img_bgr.shape[:2]

    # 转灰度做阈值更稳一些
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    def corner_mean():
        # 取四角各一块小区域估计背景
        s = max(5, min(h, w) // 20)  # 小块大小
        patches = [
            gray[0:s, 0:s],
            gray[0:s, w - s:w],
            gray[h - s:h, 0:s],
            gray[h - s:h, w - s:w],
        ]
        return float(np.mean([np.mean(p) for p in patches]))

    if mode == "auto":
        m = corner_mean()
        # 角落很亮 -> 背景偏白；很暗 -> 背景偏黑；中间值默认偏白（更常见）
        if m >= 180:
            mode2 = "white"
        else:
            mode2 = "black"
    else:
        mode2 = mode.lower()

    if mode2 == "white":
        # 背景白：灰度高，前景是灰度较低的部分
        # 前景 = gray < white_threshold
        fg = (gray < white_threshold).astype(np.uint8) * 255
    elif mode2 == "black":
        # 背景黑：灰度低，前景是灰度较高的部分
        # 前景 = gray > black_threshold
        fg = (gray > black_threshold).astype(np.uint8) * 255
    else:
        raise ValueError("bg-mode 只能是 auto/white/black")

    return fg


def postprocess_mask(fg: np.ndarray, morph_kernel: int, morph_iters: int) -> np.ndarray:
    if morph_kernel and morph_kernel > 1 and morph_iters > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_kernel, morph_kernel))
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k, iterations=morph_iters)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k, iterations=morph_iters)
    return fg


def extract_elements(
    image_path: str,
    out_dir: str = "elements",
    alpha_threshold: int = 1,
    min_area: int = 80,
    morph_kernel: int = 3,
    morph_iters: int = 1,
    connectivity: int = 8,
    bg_mode: str = "auto",
    white_threshold: int = 245,
    black_threshold: int = 10,
):
    """
    支持：
    - 4通道 BGRA：用 alpha 提前景
    - 3通道 BGR ：用简单背景阈值提前景（white/black/auto）
    输出：每个连通域保存为带透明通道 PNG
    """
    ensure_dir(out_dir)

    img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"无法读取图片: {image_path}")

    if img.ndim != 3 or img.shape[2] not in (3, 4):
        raise ValueError("输入图片必须是 3 通道(BGR)或 4 通道(BGRA)")

    has_alpha = (img.shape[2] == 4)

    if has_alpha:
        img_bgra = img
        fg = build_foreground_mask_from_alpha(img_bgra, alpha_threshold)
    else:
        img_bgr = img
        fg = build_foreground_mask_no_alpha(
            img_bgr, mode=bg_mode, white_threshold=white_threshold, black_threshold=black_threshold
        )

    fg = postprocess_mask(fg, morph_kernel, morph_iters)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=connectivity)

    saved = 0
    for label in range(1, num_labels):
        x, y, w, h, area = stats[label]
        if area < min_area:
            continue

        comp_mask = (labels == label).astype(np.uint8) * 255
        comp_mask_roi = comp_mask[y:y + h, x:x + w]

        if has_alpha:
            roi = img_bgra[y:y + h, x:x + w].copy()
            # 仅保留该组件的 alpha
            roi_a = roi[:, :, 3]
            roi[:, :, 3] = cv2.bitwise_and(roi_a, comp_mask_roi)
        else:
            # 无 alpha：把 BGR ROI 转成 BGRA，并用组件 mask 作为 alpha
            roi_bgr = img[y:y + h, x:x + w].copy()
            roi = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2BGRA)
            roi[:, :, 3] = comp_mask_roi

        out_path = os.path.join(out_dir, f"element_{saved:03d}.png")
        cv2.imwrite(out_path, roi)
        saved += 1

    return saved, has_alpha


def main():
    parser = argparse.ArgumentParser(description="PNG 元素分离（基础要求，支持无 alpha PNG）")
    parser.add_argument("image", help="输入图片路径，例如 test_image.png")
    parser.add_argument("--out", default="elements", help="输出目录，默认 elements/")
    parser.add_argument("--alpha-threshold", type=int, default=1, help="alpha 阈值（有 alpha 时有效），默认 1")
    parser.add_argument("--min-area", type=int, default=80, help="最小连通域面积过滤，默认 80")
    parser.add_argument("--morph-kernel", type=int, default=3, help="形态学核大小(奇数)，默认 3")
    parser.add_argument("--morph-iters", type=int, default=1, help="形态学迭代次数，默认 1")
    parser.add_argument("--connectivity", type=int, default=8, choices=[4, 8], help="连通性 4 或 8，默认 8")

    # 无 alpha 时的背景假设
    parser.add_argument("--bg-mode", default="auto", choices=["auto", "white", "black"],
                        help="无 alpha 时的背景模式：auto/white/black")
    parser.add_argument("--white-threshold", type=int, default=245,
                        help="bg-mode=white 时，灰度>=该值视为背景，默认 245")
    parser.add_argument("--black-threshold", type=int, default=10,
                        help="bg-mode=black 时，灰度<=该值视为背景，默认 10")

    args = parser.parse_args()

    count, has_alpha = extract_elements(
        image_path=args.image,
        out_dir=args.out,
        alpha_threshold=args.alpha_threshold,
        min_area=args.min_area,
        morph_kernel=args.morph_kernel,
        morph_iters=args.morph_iters,
        connectivity=args.connectivity,
        bg_mode=args.bg_mode,
        white_threshold=args.white_threshold,
        black_threshold=args.black_threshold,
    )
    print(f"检测到 alpha 通道: {has_alpha}")
    print(f"完成：共导出 {count} 个元素到目录: {args.out}")


if __name__ == "__main__":
    main()