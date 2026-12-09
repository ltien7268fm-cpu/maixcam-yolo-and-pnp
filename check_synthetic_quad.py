#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""合成凸四边形自测：JSON 字段、顺时针 TL-TR-BR-BL，以及 YOLO 行格式。

不读取 raw_images，也不启动训练。在临时目录里画一张图，走脚本 1 和脚本 2 的命令行。

用法:
    python check_synthetic_quad.py
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
GT = np.array(
    [
        [180.0, 70.0],  # TL
        [520.0, 120.0],  # TR
        [470.0, 390.0],  # BR
        [110.0, 300.0],  # BL
    ],
    dtype=np.float32,
)
IMAGE_SIZE = (480, 640)  # height, width
POINT_TOL = 6.0


def load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / filename)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载 {filename}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def assert_true(cond: bool, message: str) -> None:
    if not cond:
        raise AssertionError(message)


def assert_order(points: np.ndarray, order_corners, signed_area) -> None:
    ordered = order_corners(points)
    sums = ordered[:, 0] + ordered[:, 1]
    assert_true(int(np.argmin(sums)) == 0, f"x+y 最小的点不在索引 0: {ordered}")
    assert_true(signed_area(ordered) > 0, f"点序不是顺时针: {ordered}")
    # Clockwise step: each edge turns right in image coordinates (positive cross).
    for i in range(4):
        a = ordered[i]
        b = ordered[(i + 1) % 4]
        c = ordered[(i + 2) % 4]
        cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        assert_true(cross > 0, f"索引 {i} 处不是顺时针转弯: {ordered}")


def check_order_function(auto) -> None:
    assert_order(GT, auto.order_corners, auto.signed_area)
    shuffled = GT[[2, 0, 3, 1]]
    ordered = auto.order_corners(shuffled)
    for i in range(4):
        dist = float(np.linalg.norm(ordered[i] - GT[i]))
        assert_true(dist < 1e-3, f"打乱后点 {i} 未回到 TL-TR-BR-BL，偏差 {dist}")
    ccw = GT[[0, 3, 2, 1]]
    ordered_ccw = auto.order_corners(ccw)
    for i in range(4):
        dist = float(np.linalg.norm(ordered_ccw[i] - GT[i]))
        assert_true(dist < 1e-3, f"逆时针输入的点 {i} 未转回顺时针，偏差 {dist}")
    rotated = np.roll(GT, 2, axis=0)
    ordered_rot = auto.order_corners(rotated)
    for i in range(4):
        dist = float(np.linalg.norm(ordered_rot[i] - GT[i]))
        assert_true(dist < 1e-3, f"旋转起点后点 {i} 未对齐，偏差 {dist}")


def draw_quad(path: Path) -> None:
    height, width = IMAGE_SIZE
    image = np.full((height, width, 3), 255, dtype=np.uint8)
    poly = np.round(GT).astype(np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(image, [poly], (20, 20, 20))
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", image)
    assert_true(bool(ok), "合成图编码失败")
    buf.tofile(str(path))


def run_script(script: str, args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(ROOT / script), *args],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


def check_json(payload: dict, auto) -> np.ndarray:
    assert_true(payload.get("imageData") is None, "imageData 必须为 null")
    assert_true("imagePath" in payload and payload["imagePath"], "缺少 imagePath")
    assert_true(payload.get("imageWidth") == IMAGE_SIZE[1], "imageWidth 不对")
    assert_true(payload.get("imageHeight") == IMAGE_SIZE[0], "imageHeight 不对")
    for key in ("version", "flags", "shapes", "imagePath", "imageData", "imageHeight", "imageWidth"):
        assert_true(key in payload, f"JSON 缺少字段 {key}")

    shapes = payload["shapes"]
    assert_true(len(shapes) == 5, f"应有 1 个矩形 + 4 个点，实际 {len(shapes)}")
    group_ids = {shape.get("group_id") for shape in shapes}
    assert_true(group_ids == {1}, f"group_id 应同为 1，实际 {group_ids}")

    rects = [shape for shape in shapes if shape.get("shape_type") == "rectangle"]
    points = [shape for shape in shapes if shape.get("shape_type") == "point"]
    assert_true(len(rects) == 1, "矩形数量不是 1")
    assert_true(len(points) == 4, "关键点数量不是 4")
    assert_true(rects[0].get("label") == "方块", f"矩形类别不是 方块: {rects[0].get('label')}")
    labels = [shape.get("label") for shape in points]
    assert_true(labels == ["pt0", "pt1", "pt2", "pt3"], f"点标签顺序不对: {labels}")

    corners = []
    for shape in points:
        pts = shape["points"]
        assert_true(len(pts) == 1 and len(pts[0]) == 2, f"{shape['label']} 点格式不对: {pts}")
        corners.append(pts[0])
    detected = np.asarray(corners, dtype=np.float32)
    for i in range(4):
        dist = float(np.linalg.norm(detected[i] - GT[i]))
        assert_true(dist <= POINT_TOL, f"pt{i} 偏离合成角点 {dist:.2f}px，检测 {detected[i]}，期望 {GT[i]}")
    assert_true(auto.signed_area(detected) > 0, "检测点序不是顺时针")
    sums = detected[:, 0] + detected[:, 1]
    assert_true(int(np.argmin(sums)) == 0, "检测结果的索引 0 不是 x+y 最小的点")

    rect_pts = rects[0]["points"]
    assert_true(len(rect_pts) == 2, f"矩形点格式不对: {rect_pts}")
    xmin, ymin, xmax, ymax = auto.expanded_bbox(detected, IMAGE_SIZE[1], IMAGE_SIZE[0], auto.BBOX_PAD)
    got = (rect_pts[0][0], rect_pts[0][1], rect_pts[1][0], rect_pts[1][1])
    for name, actual, expect in zip(("xmin", "ymin", "xmax", "ymax"), got, (xmin, ymin, xmax, ymax)):
        assert_true(abs(actual - expect) < 0.05, f"矩形 {name}={actual}，期望 {expect}")
    return detected


def check_yolo(out_dir: Path, detected: np.ndarray) -> None:
    label_path = out_dir / "labels" / "train" / "quad.txt"
    assert_true(label_path.is_file(), f"缺少 {label_path}")
    val_labels = list((out_dir / "labels" / "val").glob("*.txt"))
    assert_true(val_labels == [], f"只有一张图，不应进 val: {val_labels}")
    line = label_path.read_text(encoding="utf-8").strip().split()
    assert_true(len(line) == 17, f"YOLO 行应有 17 列，实际 {len(line)}: {line}")
    nums = [float(part) for part in line]
    assert_true(int(nums[0]) == 0, f"方块 的 class_id 应为 0，实际 {nums[0]}")
    for value in nums[1:]:
        assert_true(0.0 <= value <= 1.0 or value == 2.0, f"坐标越界: {line}")
    vis = [int(line[i]) for i in (7, 10, 13, 16)]
    assert_true(vis == [2, 2, 2, 2], f"可见性应为 2: {vis}")

    width, height = IMAGE_SIZE[1], IMAGE_SIZE[0]
    for i in range(4):
        x = nums[5 + i * 3] * width
        y = nums[6 + i * 3] * height
        dist = float(np.hypot(x - detected[i, 0], y - detected[i, 1]))
        assert_true(dist < 0.05, f"YOLO 第 {i} 点与 JSON 不一致，偏差 {dist}")

    yaml_text = (out_dir / "dataset.yaml").read_text(encoding="utf-8")
    assert_true("kpt_shape: [4, 3]" in yaml_text, "dataset.yaml 缺少 kpt_shape: [4, 3]")
    for name in ("方块", "矩形图片", "三角", "塑料瓶"):
        assert_true(name in yaml_text, f"dataset.yaml 缺少类别 {name}")
    report = (out_dir / "convert_report.txt").read_text(encoding="utf-8")
    assert_true("objects=1" in report, f"转换报告未记下 1 个目标:\n{report}")


def check_skip_path(converter, images_dir: Path, out_dir: Path) -> None:
    """A second JSON missing pt3 must be skipped and named in the report."""
    broken = {
        "version": "2.5.0",
        "flags": {},
        "shapes": [
            {
                "label": "塑料瓶",
                "points": [[0, 0], [10, 10]],
                "group_id": 1,
                "shape_type": "rectangle",
                "flags": {},
            },
            {
                "label": "pt0",
                "points": [[1, 1]],
                "group_id": 1,
                "shape_type": "point",
                "flags": {},
            },
        ],
        "imagePath": "broken.png",
        "imageData": None,
        "imageHeight": 32,
        "imageWidth": 32,
    }
    # Park the broken sample beside the good one and convert again.
    json_dir = images_dir.parent / "auto_labels_json"
    (json_dir / "broken.json").write_text(json.dumps(broken), encoding="utf-8")
    blank = np.full((32, 32, 3), 255, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", blank)
    assert_true(bool(ok), "空白图编码失败")
    buf.tofile(str(images_dir / "broken.png"))
    result = converter.convert(json_dir, images_dir, out_dir)
    joined = "\n".join(result["notes"])
    assert_true("broken.json" in joined and "pt3" in joined, f"缺角点没有记入报告:\n{joined}")
    assert_true((out_dir / "labels" / "train" / "quad.txt").is_file(), "合格样本被缺角点样本冲掉了")
    assert_true(not (out_dir / "labels" / "train" / "broken.txt").exists(), "缺角点样本不该写出标签")
    assert_true(result["objects"] == 1, f"合格目标应仍为 1，实际 {result['objects']}")


def check_train_dry_run() -> None:
    proc = run_script("3_train_pose.py", [])
    assert_true(proc.returncode == 0, f"3_train_pose.py 退出 {proc.returncode}\n{proc.stdout}\n{proc.stderr}")
    text = proc.stdout
    for token in ("epochs:       100", "imgsz:        320", "fliplr:       0.0", "pose:         20.0", "close_mosaic: 15", "yolov8n-pose.pt"):
        assert_true(token in text, f"超参打印缺少 {token!r}:\n{text}")
    assert_true("未开训" in text, f"默认运行不应该开训:\n{text}")
    assert_true("epoch" not in text.lower() or "epochs:" in text, f"输出像是已经在训练:\n{text}")


def main() -> int:
    auto = load_module("auto_label", "1_auto_label.py")
    converter = load_module("json_to_yolo", "2_json_to_yolo.py")
    assert_true(
        tuple(auto.CLASS_NAMES) == tuple(converter.CLASS_NAMES) == ("方块", "矩形图片", "三角", "塑料瓶"),
        f"类别顺序不一致: {auto.CLASS_NAMES} vs {converter.CLASS_NAMES}",
    )
    check_order_function(auto)

    work = Path(tempfile.mkdtemp(prefix="maixcam-quad-"))
    try:
        raw = work / "raw_images"
        json_out = work / "auto_labels_json"
        vis_out = work / "debug_vis"
        yolo_out = work / "yolo_dataset"
        draw_quad(raw / "quad.png")
        labeled = run_script(
            "1_auto_label.py",
            ["--input", str(raw), "--json-out", str(json_out), "--vis-out", str(vis_out), "--label", "方块"],
        )
        assert_true(labeled.returncode == 0, f"自动标注失败\n{labeled.stdout}\n{labeled.stderr}")
        assert_true("成功标注: 1 张" in labeled.stdout, f"成功张数不对:\n{labeled.stdout}")
        assert_true("需重点复核" in labeled.stdout, "终端报告缺少复核名单")
        payload = json.loads((json_out / "quad.json").read_text(encoding="utf-8"))
        detected = check_json(payload, auto)
        assert_true((vis_out / "quad.png").is_file(), "没有写出 debug_vis")
        vis = cv2.imdecode(np.fromfile(str(vis_out / "quad.png"), dtype=np.uint8), cv2.IMREAD_COLOR)
        assert_true(vis is not None, "debug_vis 读不出来")
        green = (vis[:, :, 1] > 200) & (vis[:, :, 0] < 80) & (vis[:, :, 2] < 80)
        red = (vis[:, :, 2] > 200) & (vis[:, :, 1] < 80) & (vis[:, :, 0] < 80)
        assert_true(int(green.sum()) > 20, "可视化里没有绿框")
        assert_true(int(red.sum()) > 20, "可视化里没有红点")

        converted = run_script(
            "2_json_to_yolo.py",
            ["--json-dir", str(json_out), "--images", str(raw), "--out", str(yolo_out)],
        )
        assert_true(converted.returncode == 0, f"转换失败\n{converted.stdout}\n{converted.stderr}")
        check_yolo(yolo_out, detected)
        check_skip_path(converter, raw, yolo_out)
    except Exception:
        print(f"自测失败，临时目录保留在 {work}", file=sys.stderr)
        raise
    else:
        shutil.rmtree(work, ignore_errors=True)

    check_train_dry_run()
    print("合成四边形检查通过：JSON 为 null imageData，点序为顺时针 TL-TR-BR-BL，YOLO 行与 kpt_shape 正确。")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except AssertionError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        raise SystemExit(1)
