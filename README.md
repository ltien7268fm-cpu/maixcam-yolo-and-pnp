# maixcam-yolo-and-pnp

PC 端为 MaixCAM Pro 准备 4 角点标注和 YOLOv8n-pose 微调数据。这一轮只包含三个脚本，不上板，也不跑 100 epoch。

类别 id 固定为：

| id | 名称 |
| --- | --- |
| 0 | 方块 |
| 1 | 矩形图片 |
| 2 | 三角 |
| 3 | 塑料瓶 |

关键点标签固定为 `pt0` `pt1` `pt2` `pt3`，顺序是左上、右上、右下、左下。

```text
raw_images/            原始图
auto_labels_json/      X-AnyLabeling JSON（imageData 为 null）
debug_vis/             绿框、红点和角点编号
yolo_dataset/          8:2 划分后的 pose 数据，含 kpt_shape: [4, 3]
1_auto_label.py
2_json_to_yolo.py
3_train_pose.py
```

依赖只有 `opencv-python`、`numpy`、`ultralytics`。

```bash
pip install -r requirements.txt
python 1_auto_label.py --label 方块
python 2_json_to_yolo.py
python 3_train_pose.py          # 只打印锁定超参
python 3_train_pose.py --train  # 复核完数据后再开训
python check_synthetic_quad.py  # 合成凸四边形，检查 JSON 和点序
python 4_range_fixed.py --self-check
python 4_range_fixed.py --height-mm 200 --pixels 148
```

`4_range_fixed_maix.py` 放到 MaixVision 里运行。它打开 `camera.Camera(320, 224)`，用占位瓶高估算距离。电脑上没有 `maix` 模块，不要在 PC 上跑这个文件。

`4_range_fixed.py` 是单独的简单测距：相机固定在机械臂上，机械臂不动，只估算物体到镜头的距离。距离一律打印，不按 30 cm 截断。脚本顶部的 `PLACEHOLDER_HEIGHT_MM` 是占位高度，后期按实拍物体改。

默认 `MODE=canny`。`1_auto_label.py` 顶部的 HSV 上下限是占位值，拿到实拍后再改。拟合不是 4 个凸顶点时用最小外接矩形兜底，并在终端列入「需重点复核」。
