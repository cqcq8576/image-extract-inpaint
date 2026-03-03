图像元素分离与背景修复（SAM2 / YOLO-seg / LaMa ONNX）

结构说明

- yolov8s-seg.pt：YOLOv8 segmentation 权重（用于实例分割）

- elements_basic/：基础方法导出的元素（传统图像处理基线）
- elements_ui/：针对 UI 截图做了特化的导出结果
- elements_sam2/：SAM2 自动分割导出的元素
- elements_yolo/：YOLO + segmentation 导出的元素

- fixed_sam2/：对 elements_sam2 产生的洞做 LaMa 修复后的背景结果
- fixed_yolo/：对 elements_yolo 产生的洞做 LaMa 修复后的背景结果

- test_image_easy.png：白底产品图
- test_image_mid.png：手机 UI 截图
- test_image_hard.png：自然场景图

---

环境与依赖

建议：Python 3.10/3.11。

安装核心依赖

pip install -U pip
pip install numpy opencv-python

pip install ultralytics
> 需要 yolov8-seg.pt 权重文件

SAM2 自动分割
用于“无需类别、通用分割”的尝试：

- 需要安装 sam2
- 需要下载 SAM2.1 权重 + 对应 yaml 配置
https://github.com/JinsuaFeito-dev/segment-anything-2?tab=readme-ov-file

同时需要 PyTorch：

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

LaMa 背景修复（ONNX 推理）

pip install onnxruntime-gpu

- 需要lama_fp32.onnx文件
https://huggingface.co/Carve/LaMa-ONNX/tree/main



快速开始（推荐：YOLO-seg 分离 + LaMa ROI 修复）

1) 用 YOLO-seg 分离元素（输出 RGBA + meta.json）

python extract_yolo_seg.py test_image_hard.png ^
  --out elements_yolo ^
  --weights yolov8s-seg.pt ^
  --conf 0.25 ^
  --min-area-ratio 0.01 ^
  --save-vis

输出：
- elements_yolo/element_0000.png ...（每个元素一张 RGBA PNG）
- elements_yolo/meta.json（记录 bbox/score/class 等）
- elements_yolo/vis.png（可视化）

2) 用 LaMa ONNX 进行背景修复

python inpaint_background_lama_onnx_512.py ^
  --image test_image_hard.png ^
  --elements-dir elements_yolo ^
  --meta elements_yolo\meta.json ^
  --model models\lama_fp32.onnx ^
  --out fixed_yolo\background_filled.png ^
  --save-mask fixed_yolo\hole_mask.png ^
  --device auto ^
  --save-roi-debug

输出：
- fixed_yolo/background_filled.png：修复后的背景
- fixed_yolo/hole_mask.png：洞 mask
- fixed_yolo/roi.png / roi_mask.png / roi_out.png：调试 ROI（可选）

---



思路演进：从 basic → UI 特化 → SAM2 → YOLO-seg

---

1) extract_basic.py：先从最容易的纯色背景产品图入手

一开始我们先假设测试图背景颜色比较统一，前景与背景在亮度上有明显差异。  
所以 extract_basic.py 的做法非常朴素但有效：

1. 拿到前景二值 mask
   - 如果输入 PNG 自带 alpha（BGRA），那最简单：alpha > alpha_threshold就是前景。
   - 如果没有 alpha（普通 BGR），就用“背景颜色阈值”做粗分割
2. 形态学去噪
   - 用 OPEN + CLOSE 去掉小噪点、填补小孔洞（morph_kernel/morph_iters）
3. 连通域分割得到“元素”
   - connectedComponentsWithStats 把前景 mask 划分成多个连通域
   - 每个连通域裁剪 ROI，转成 BGRA，把连通域 mask 写进 alpha 通道

这一方法的好处是：跑得快、依赖少、对 easy 图很稳。  
但它的缺点也很明显：只要背景不是“近似纯色”，比如 UI 截图（渐变、阴影、图标底板）或自然图（草地、纹理、复杂光照），这个思路就会失效——前景/背景根本没法靠一个亮度阈值分开。

---

2) extract_ui.py：basic 在手机桌面 UI 上失效，于是可以写一个“懂 UI”的特化版本

UI 截图里最大的特点是：元素并不是“颜色上突出的前景”，而是大量规则形状（圆角矩形图标底板、成组对齐的 icon）。  
所以 extract_ui.py 不再试图做“全图前景分割”，而是换一种思路：

1. 先找“图标底板候选框”
   - 灰度 + 高斯模糊
   - Canny 边缘检测（canny1/canny2）
   - 形态学 close 把边缘连起来（`morph_kernel/morph_iters`）
   - 找外轮廓 findContours
   - 对每个轮廓做一组“很 UI 的规则过滤”
   - 最后对候选框做一次 NMS，避免重复框

2. 每个候选框局部做 GrabCut 抠图
   - 对每个图标框扩大一点 padding
   - cv2.grabCut在局部 ROI 内分割前景/背景
   - 输出裁剪 ROI 的 BGRA，把 GrabCut 的前景概率结果写到 alpha
   - 用 min_alpha_area 过滤掉明显失败的结果

这个版本的关键点是用形状区分代替颜色区分。  
在 UI 图上它通常比 basic 更靠谱、也更快（因为它只在候选框区域做分割）。  
但它也有局限：它主要针对“图标底板接近正方形”的布局，对复杂自然图或非规则物体就不适用了。

---

3) extract_sam2_auto.py：面对自然图，特化规则不够用，考虑上深度学习的“通用分割”

当图片变成自然场景（人物、动物、复杂背景、非规则形状）时，靠规则和阈值很难写出通用方案，所以我们引入SAM2 的 Automatic Mask Generator  做“全图候选分割”。

extract_sam2_auto.py 的整体结构是：

1. SAM2 AMG 生成大量候选 mask
   - SAM2AutomaticMaskGenerator.generate(rgb) 输出一堆 segmentation 候选

2. 先做面积过滤
   - min_area：太小的碎片直接丢弃
   - max_area_ratio：太大的也丢弃，避免“整张图一个大 mask”

3. 再做去重/去碎片
   - dedup_by_iou：按 score 排序，IoU≥阈值的重复候选只保留高分的
   - filter_by_containment：如果一个 mask 基本被更大的 mask 包含，就丢掉

4. 导出元素
   - 用 mask 算 bbox
   - 裁 ROI，mask 作为 alpha，保存 element PNG，同时写 meta.json

---

4) extract_yolo_seg.py：最终在“要分离多个大主体”时，我们回到图像识别中常用的 YOLO 实例分割

在实验中我们发现：如果目标是“分离若干较大主体”（比如一张图里 4 只猫都要被分离出来），SAM2 AMG 的产物会更像“候选区域集合”，而不是“实例集合”；它可能把一只猫拆成几块，也可能把背景纹理当成元素。

因此我们引入了 YOLO 的实例分割（YOLO-seg）：它天然输出 “一只猫=一个实例 mask”，非常适合这类任务。

extract_yolo_seg.py 的关键点：

1. 用 ultralytics 的 YOLO(weights).predict(...) 跑 segmentation
2. 不用 masks.data直接裁
3. 改用 r.masks.xy（多边形顶点，已在原图坐标系），用 cv2.fillPoly rasterize 成 严格对齐原图的 H×W mask
4. 用 min_area / min_area_ratio把小碎片过滤，用 keep-names按类别筛选
5. 计算 bbox、裁 ROI、mask 写 alpha，输出 element PNG + meta.json

这一版的实际体验是对“多主体、需要实例级分离”的目标最稳定、最像人类预期



背景修复：

分离出元素之后，我们会得到一堆 element.png以及一个 meta.json（记录每个元素在原图上的 bbox）。背景修复的第一步永远一样：把这些元素的 alpha 贴回原图坐标，得到“洞 mask”；第二步才是选择用传统算法还是深度学习模型把洞补起来。

下面对应两份背景修复脚本。

---

1) inpaint_background.py：OpenCV inpaint 基线

这个版本的出发点很简单：先用最少依赖跑通。

做法：
1. 读取原图（自动兼容 BGRA/BGR）
2. 读取 meta.json，逐个把 element_*.png的 alpha（>0）按 bbox 贴回全图，得到 hole_mask
3. 可选：对 hole_mask 做一次膨胀，避免边缘残留
4. 调用 cv2.inpaint：
   ---method telea
   - 或 --method ns（Navier-Stokes）

适用：
- 白底产品图、小洞、规则背景
不适用：
- 大洞、自然纹理（草地/头发/复杂结构）——容易糊或出现涂抹痕迹

示例：

python inpaint_background.py ^
  --image test_image_easy.png ^
  --elements-dir elements_yolo ^
  --meta elements_yolo\meta.json ^
  --out background_filled.png ^
  --save-mask hole_mask.png ^
  --dilate 9 --dilate-iters 1 ^
  --radius 3 --method telea


---

2) inpaint_background_lama_onnx_512.py：LaMa ONNX 深度修复（最终推荐）

我们后来需要更像“真的背景”的修复效果，于是使用 LaMa 的 ONNX 模型做 inpainting。这个模型输入固定为 512×512，所以关键不是“直接整图跑”，而是：

只裁洞附近的 ROI，缩放到 512 做修复，再贴回原图。

脚本流程：
1. 和 OpenCV 版本一样先构建 hole_mask
2. 对 hole_mask 做膨胀 + feather，让边界更干净（--dilate/--feather）
3. 计算洞的 bbox，并做 --roi-margin 扩边，得到 ROI（给模型足够上下文纹理）
4. ROI 等比例 letterbox 到 512×512，喂给 ONNX：
   - image: float32，范围 0..1，shape (1,3,512,512)
   - mask: float32，0/1，shape (1,1,512,512)
5. 把输出逆变换回 ROI 尺寸，并只在洞区域按 mask 融合（洞外像素保持原样）
6. 把修复后的 ROI 覆盖回原图，得到最终背景

适用：
- 自然图、较大洞、纹理复杂背景，效果明显好于 OpenCV

示例：

python inpaint_background_lama_onnx_512.py ^
  --image test_image_hard.png ^
  --elements-dir elements_yolo ^
  --meta elements_yolo\meta.json ^
  --model models\lama_fp32.onnx ^
  --out fixed_yolo\background_filled.png ^
  --save-mask fixed_yolo\hole_mask.png ^
  --device auto ^
  --roi-margin 80 ^
  --save-roi-debug


调参建议：
- 边缘残影明显：增大 --dilate 或 --dilate-iters
- 边界太硬：增大 --feather
- 修复不自然：增大 --roi-margin

---

遇见的主要问题

1) SAM2 在 UI 图上卡很久
- UI 边缘太多导致 AMG 候选爆炸
- 解决：缩放 + points_per_side 降低 + max_masks 限制，或直接使用 YOLO-seg 路线

2）元素分离效果依赖于参数调整
- ui特化方法和sam2均需针对具体图片调整具体参数

3）元素分离效果较好的yolo+seg只能合理的分离yolo中自带的类
- 比如对于手机ui图就无能为力，若要增加识别类需要额外的训练

4) LaMa 修复偏糊
- 原因：固定 512 输入，整图缩小会丢细节，且背景修复依赖于元素分离


---
