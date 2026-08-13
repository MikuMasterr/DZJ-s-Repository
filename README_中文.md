# YOLO11 火情检测：P2+BiFPN 后续 Loss + 分辨率迭代包

## 这次为什么不再继续堆注意力

你目前的结果已经说明：

- **P2 是主增益**：对小火焰/远距离目标非常关键；
- BiFPN 有小幅正增益，可以保留；
- DCNv2 下降；
- CoordAtt / DySample / SimAM 整体没有形成稳定、足够大的提升。

因此下一步转向 **边界框回归损失 + 输入分辨率**，重点不是继续刷 mAP50，而是提升：

1. `mAP50-95`
2. `mAP75`
3. 小目标定位质量

---

# 最重要：使用你原来的 P2+BiFPN YAML

**本压缩包故意没有重新造一个 BiFPN 网络。**

原因是你前两轮已经出现同名 P2 模型复跑结果不一致的问题。如果我重新写一个“看起来一样”的 P2+BiFPN YAML，它和你旧实验结构稍有差异，论文消融就不公平。

所以请把本文件夹直接解压到你**当前工程**里，然后：

- `--model` 指向你之前跑出最佳结果的 **原始 P2+BiFPN `.yaml`**；
- `--reference-args` 指向该最佳运行目录自动保存的 **`args.yaml`**。

例如：

```text
project/
├─ train_fire_loss_iterations.py
├─ fire_iou_losses.py
├─ check_loss_patch.py
├─ models/
│  └─ yolo11n_p2_bifpn.yaml        ← 你原来的，不要换
└─ runs/
   └─ ablation_yolo11n_p2_bifpn/
      ├─ args.yaml                  ← 直接继承旧训练设置
      └─ weights/
```

这样 epochs、batch、optimizer、augmentation、seed 等会尽量沿用旧实验，解决公平性问题。

---

# 实验设计

## Stage 1：Loss 消融（先跑这个）

| 实验 | 结构 | Loss | imgsz |
|---|---|---|---:|
| E0 | 原 P2+BiFPN | CIoU | 640 |
| E1 | 原 P2+BiFPN | WIoU-v3 | 640 |
| E2 | 原 P2+BiFPN | Shape-IoU | 640 |
| E3 | 原 P2+BiFPN | Inner-CIoU | 640 |

### E0 必须重跑

不要直接把很早以前的 P2+BiFPN 结果和新 Loss 混在一起。E0 用同一个脚本、同一个环境、同一个 reference args 重新跑一次，作为**真正公平的 Control**。

### 默认参数

- WIoU-v3：`alpha=1.7, delta=2.7, momentum=0.01`
- Shape-IoU：`scale=0.0`（作者公开代码默认值）
- Inner-CIoU：`ratio=0.80`

`Inner ratio=0.80` 是针对你当前“mAP50 已经较高、希望继续提高 mAP75”的实验设置，不应写成论文规定的唯一值。如 E3 有明显效果，再补 `ratio=0.7/0.8/0.9` 的小消融。

---

# Stage 2：分辨率

Stage 1 完成后，脚本可以自动按 **validation mAP50-95** 选 E0-E3 中最好的 Loss，然后重新从同一个 `yolo11n.pt` 起点训练：

| 实验 | Loss | imgsz |
|---|---|---:|
| E4 | Stage-1 winner | 800 |
| E5 | Stage-1 winner | 960 |

注意：不是从 Stage-1 的 `best.pt` 接着微调，而是重新建立同一结构、重新加载同一个 `yolo11n.pt`，保证分辨率实验也干净。

---

# 使用步骤

## 1. 一定使用原来的 Python/Ultralytics 环境

**不要为了这个包升级 Ultralytics。**

先：

```bash
python check_loss_patch.py
```

看到：

```text
Standalone IoU formulas + gradient test: OK
Ultralytics BboxLoss compatibility: OK
Runtime patch/restore test: OK
```

再长时间训练。

本包使用 runtime patch，不修改 `site-packages`。当前 Ultralytics 的检测 `BboxLoss` 会在 box loss 中调用 `bbox_iou(..., CIoU=True)`；本包只替换这一处回归 IoU 计算，DFL、TaskAlignedAssigner、推理均不改。

---

## 2. 先检查旧 run 参数

```bash
python inspect_reference_run.py runs/ablation_yolo11n_p2_bifpn/args.yaml
```

确认：

- model
- data
- epochs
- batch
- imgsz
- optimizer
- lr0/lrf
- mosaic/close_mosaic
- seed

是你当时真正使用的值。

---

## 3. 跑 Stage 1

```bash
python train_fire_loss_iterations.py \
  --reference-args runs/ablation_yolo11n_p2_bifpn/args.yaml \
  --model models/yolo11n_p2_bifpn.yaml \
  --weights yolo11n.pt \
  --stage loss
```

Windows 也可以直接编辑并双击：

```text
run_stage1_windows.bat
```

---

## 4. Stage 1 跑完后再跑分辨率

自动选择 E0-E3 中 validation mAP50-95 最高的 Loss：

```bash
python train_fire_loss_iterations.py \
  --reference-args runs/ablation_yolo11n_p2_bifpn/args.yaml \
  --model models/yolo11n_p2_bifpn.yaml \
  --weights yolo11n.pt \
  --stage resolution \
  --best-loss auto
```

也可以一次性跑完整 E0-E5：

```bash
python train_fire_loss_iterations.py \
  --reference-args runs/ablation_yolo11n_p2_bifpn/args.yaml \
  --model models/yolo11n_p2_bifpn.yaml \
  --weights yolo11n.pt \
  --stage all
```

---

# 统一 Test

```bash
python evaluate_fire_loss_iterations.py \
  --project runs_fire_loss_iterations \
  --data data.yaml \
  --split test \
  --device 0
```

输出：

```text
runs_fire_loss_iterations/comparison_test.csv
```

重点比较：

1. `mAP50-95`
2. `mAP75`
3. Recall
4. Precision

如果某个 Loss 只提高 mAP50、但 mAP75/mAP50-95 不升，不建议作为最终创新。

---

# 如果 Inner-CIoU 最好

再追加一个很小的 ratio 消融即可：

```bash
--inner-ratio 0.7
--inner-ratio 0.8
--inner-ratio 0.9
```

不要一上来就跑 ratio sweep；先确认 E3 是否值得继续。

# 如果 Shape-IoU 最好

可以再做：

```bash
--shape-scale 0.0
--shape-scale 0.5
--shape-scale 1.0
```

同样只在有明确正增益后再做。

# 如果所有新 Loss 都不如 E0

这是完全可以接受的结果。此时最终模型就保留：

```text
YOLO11n + P2 + BiFPN
```

然后直接进入 800/960 分辨率和 Hard Negative Mining，不要为了“创新点数量”硬塞无效模块。

---

# 论文最终建议消融结构

建议最终表格呈现：

```text
YOLO11n
+ P2
+ P2 + BiFPN
+ P2 + BiFPN + best IoU Loss
+ P2 + BiFPN + best IoU Loss + high-resolution input
```

再单独做 Hard Negative / fire-like interference test，会比继续堆注意力模块更完整。
