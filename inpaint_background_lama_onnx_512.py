#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import argparse
import numpy as np
import cv2
import onnxruntime as ort


# ---------- IO & mask build ----------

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

        a = (rgba[:, :, 3] > 0).astype(np.uint8) * 255

        bh, bw = (y1 - y0), (x1 - x0)
        if a.shape[0] != bh or a.shape[1] != bw:
            a = cv2.resize(a, (bw, bh), interpolation=cv2.INTER_NEAREST)

        hole[y0:y1, x0:x1] = cv2.bitwise_or(hole[y0:y1, x0:x1], a)

    return hole


def postprocess_mask(mask_u8: np.ndarray, dilate_k: int, dilate_iters: int, feather_k: int):
    m = mask_u8.copy()

    if dilate_k > 1 and dilate_iters > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_k, dilate_k))
        m = cv2.dilate(m, k, iterations=dilate_iters)

    # feather：让边界更柔一点，减少硬边伪影；再二值化回去
    if feather_k and feather_k > 1:
        if feather_k % 2 == 0:
            feather_k += 1
        blur = cv2.GaussianBlur(m, (feather_k, feather_k), 0)
        m = (blur > 10).astype(np.uint8) * 255

    return m


def bbox_from_mask_u8(mask_u8: np.ndarray):
    ys, xs = np.where(mask_u8 > 0)
    if len(xs) == 0:
        return None
    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()
    return int(x0), int(y0), int(x1 + 1), int(y1 + 1)


def expand_bbox(bbox, H: int, W: int, margin: int):
    x0, y0, x1, y1 = bbox
    x0 = max(0, x0 - margin)
    y0 = max(0, y0 - margin)
    x1 = min(W, x1 + margin)
    y1 = min(H, y1 + margin)
    return x0, y0, x1, y1


# ---------- 512 letterbox helpers ----------

def letterbox_to_512(img: np.ndarray, is_mask: bool):
    """
    等比例缩放 + pad 到 512x512。
    返回：img_512, scale, pad_left, pad_top, new_w, new_h
    """
    h, w = img.shape[:2]
    target = 512

    scale = min(target / w, target / h)
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))

    interp = cv2.INTER_NEAREST if is_mask else cv2.INTER_AREA
    resized = cv2.resize(img, (new_w, new_h), interpolation=interp)

    pad_left = (target - new_w) // 2
    pad_right = target - new_w - pad_left
    pad_top = (target - new_h) // 2
    pad_bottom = target - new_h - pad_top

    border_val = 0 if is_mask else (0, 0, 0)
    out = cv2.copyMakeBorder(
        resized, pad_top, pad_bottom, pad_left, pad_right,
        borderType=cv2.BORDER_CONSTANT, value=border_val
    )
    return out, scale, pad_left, pad_top, new_w, new_h


def unletterbox_from_512(img_512: np.ndarray, out_hw, scale, pad_left, pad_top, new_w, new_h, interp=cv2.INTER_LINEAR):
    out_h, out_w = out_hw
    crop = img_512[pad_top:pad_top + new_h, pad_left:pad_left + new_w]
    out = cv2.resize(crop, (out_w, out_h), interpolation=interp)
    return out


def bgr_to_onnx_input(bgr_512: np.ndarray):
    rgb = cv2.cvtColor(bgr_512, cv2.COLOR_BGR2RGB)
    x = rgb.astype(np.float32) / 255.0
    x = np.transpose(x, (2, 0, 1))  # CHW
    return x[None, ...]  # 1,3,512,512


def mask_to_onnx_input(mask_512_u8: np.ndarray):
    m = (mask_512_u8 > 0).astype(np.float32)  # 0/1
    return m[None, None, ...]  # 1,1,512,512


def onnx_output_to_bgr(out: np.ndarray):
    x = out[0]  # 3,512,512
    x_min = float(x.min())
    x_max = float(x.max())

    # 像你这个：0..255
    if x_min >= 0.0 and x_max > 1.5:
        x = np.clip(x, 0.0, 255.0)
        hwc = np.transpose(x, (1, 2, 0))
        rgb = hwc.astype(np.uint8)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    # 0..1
    x = np.clip(x, 0.0, 1.0)
    hwc = np.transpose(x, (1, 2, 0))
    rgb = (hwc * 255.0).astype(np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


# ---------- blending ----------

def blend_by_mask(original_bgr: np.ndarray, filled_bgr: np.ndarray, hole_mask_u8: np.ndarray):
    m = (hole_mask_u8 > 0).astype(np.float32)[..., None]
    out = filled_bgr.astype(np.float32) * m + original_bgr.astype(np.float32) * (1.0 - m)
    return np.clip(out, 0, 255).astype(np.uint8)


# ---------- main inpaint ----------

def create_session(model_path: str, device: str):
    providers = ort.get_available_providers()
    prefer_gpu = (device in ("auto", "cuda")) and ("CUDAExecutionProvider" in providers)
    ort_providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if prefer_gpu else ["CPUExecutionProvider"]

    sess_opt = ort.SessionOptions()
    sess_opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # 降低日志噪声
    sess_opt.log_severity_level = 3

    return ort.InferenceSession(model_path, sess_options=sess_opt, providers=ort_providers), ort_providers


def inpaint_roi_with_lama512(session: ort.InferenceSession, roi_bgr: np.ndarray, roi_mask_u8: np.ndarray):
    # letterbox ROI 到 512
    roi_512, scale, pl, pt, nw, nh = letterbox_to_512(roi_bgr, is_mask=False)
    m_512, _, _, _, _, _ = letterbox_to_512(roi_mask_u8, is_mask=True)

    inp_img = bgr_to_onnx_input(roi_512)
    inp_mask = mask_to_onnx_input(m_512)

    out = session.run(["output"], {"image": inp_img, "mask": inp_mask})[0]
    print("out shape:", out.shape)
    print("out min/max:", float(out.min()), float(out.max()))
    print("out mean:", float(out.mean()))
    print("inp_img min/max:", float(inp_img.min()), float(inp_img.max()))
    print("inp_mask unique:", np.unique(inp_mask))
    out_bgr_512 = onnx_output_to_bgr(out)

    # 逆变换回 ROI 尺寸
    out_roi = unletterbox_from_512(out_bgr_512, roi_bgr.shape[:2], scale, pl, pt, nw, nh, interp=cv2.INTER_LINEAR)

    # 只替换洞区域
    out_roi = blend_by_mask(roi_bgr, out_roi, roi_mask_u8)
    return out_roi


def main():
    p = argparse.ArgumentParser(description="LaMa ONNX(512固定输入) ROI 背景修复（适合大图/多主体，避免整图缩512）")
    p.add_argument("--image", required=True, help="原图路径")
    p.add_argument("--elements-dir", required=True, help="元素目录（含 element_*.png）")
    p.add_argument("--meta", required=True, help="meta.json 路径")
    p.add_argument("--model", required=True, help="LaMa ONNX 模型，如 models/lama_fp32.onnx")
    p.add_argument("--out", default="background_filled.png", help="输出路径")

    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--dilate", type=int, default=9, help="洞mask膨胀核大小(奇数)")
    p.add_argument("--dilate-iters", type=int, default=1)
    p.add_argument("--feather", type=int, default=7, help="洞mask软边核(奇数)，0关闭")
    p.add_argument("--save-mask", default="", help="保存全图洞mask路径")

    p.add_argument("--roi-margin", type=int, default=80, help="ROI 扩边像素（覆盖纹理上下文）")
    p.add_argument("--save-roi-debug", action="store_true", help="保存 ROI 调试图（roi.png/roi_mask.png/roi_out.png）")
    args = p.parse_args()

    bgr = load_bgr(args.image)
    H, W = bgr.shape[:2]

    hole = build_hole_mask_from_meta(args.elements_dir, args.meta, H, W)
    hole = postprocess_mask(hole, args.dilate, args.dilate_iters, args.feather)

    if args.save_mask:
        cv2.imwrite(args.save_mask, hole)

    bb = bbox_from_mask_u8(hole)
    if bb is None:
        print("[info] 洞 mask 为空，无需修复")
        cv2.imwrite(args.out, bgr)
        return

    bb = expand_bbox(bb, H, W, args.roi_margin)
    x0, y0, x1, y1 = bb

    roi = bgr[y0:y1, x0:x1].copy()
    roi_m = hole[y0:y1, x0:x1].copy()

    session, providers = create_session(args.model, args.device)
    print(f"[info] onnxruntime providers: {providers}")

    roi_out = inpaint_roi_with_lama512(session, roi, roi_m)

    if args.save_roi_debug:
        base = os.path.dirname(args.out) or "."
        cv2.imwrite(os.path.join(base, "roi.png"), roi)
        cv2.imwrite(os.path.join(base, "roi_mask.png"), roi_m)
        cv2.imwrite(os.path.join(base, "roi_out.png"), roi_out)

    out = bgr.copy()
    out[y0:y1, x0:x1] = roi_out
    cv2.imwrite(args.out, out)
    print(f"完成：输出 {args.out}")


if __name__ == "__main__":
    main()