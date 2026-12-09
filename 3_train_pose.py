#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""YOLOv8n-pose 微调启动脚本。超参按 MaixCAM Pro 任务书锁定。

默认只校验并打印超参，不下载权重、不开训。数据集复核完成后再加 --train。

锁定值:
    model         yolov8n-pose.pt
    epochs        100
    imgsz         320
    fliplr        0.0     关闭水平翻转，避免顺时针角点被镜像成逆时针
    pose          20.0    提高关键点损失权重
    close_mosaic  15      最后 15 轮关闭 mosaic

用法（在项目根目录）:
    python 3_train_pose.py
    python 3_train_pose.py --train
    python 3_train_pose.py --train --data yolo_dataset/dataset.yaml --weights yolov8n-pose.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

WEIGHTS = "yolov8n-pose.pt"
EPOCHS = 100
IMGSZ = 320
FLIPLR = 0.0
POSE = 20.0
CLOSE_MOSAIC = 15


def _utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8")
        except (OSError, ValueError):
            pass


def train_overrides(data: Path, weights: str) -> dict:
    return {
        "model": weights,
        "data": str(data),
        "epochs": EPOCHS,
        "imgsz": IMGSZ,
        "fliplr": FLIPLR,
        "pose": POSE,
        "close_mosaic": CLOSE_MOSAIC,
    }


def validate_overrides(overrides: dict) -> None:
    """Ask ultralytics to parse the locked keys. This does not start training."""
    from ultralytics.cfg import get_cfg

    cfg = get_cfg(overrides=overrides)
    expected = {
        "epochs": EPOCHS,
        "imgsz": IMGSZ,
        "fliplr": FLIPLR,
        "pose": POSE,
        "close_mosaic": CLOSE_MOSAIC,
    }
    mismatches = []
    for key, value in expected.items():
        got = getattr(cfg, key)
        if got != value:
            mismatches.append(f"{key}: 期望 {value}，ultralytics 读到 {got}")
    if mismatches:
        raise RuntimeError("超参未被 ultralytics 按原值接受:\n" + "\n".join(mismatches))


def print_overrides(overrides: dict) -> None:
    print("YOLOv8n-pose 微调超参（未启动训练）")
    print(f"  model:        {overrides['model']}")
    print(f"  data:         {overrides['data']}")
    print(f"  epochs:       {overrides['epochs']}")
    print(f"  imgsz:        {overrides['imgsz']}")
    print(f"  fliplr:       {overrides['fliplr']}")
    print(f"  pose:         {overrides['pose']}")
    print(f"  close_mosaic: {overrides['close_mosaic']}")


def run(data: Path, weights: str, train: bool) -> int:
    overrides = train_overrides(data, weights)
    try:
        validate_overrides(overrides)
    except Exception as exc:
        print(f"ultralytics 无法接受这组超参: {exc}", file=sys.stderr)
        return 1

    print_overrides(overrides)
    if not train:
        print("未开训。确认 yolo_dataset 已复核后执行: python 3_train_pose.py --train")
        return 0

    if not data.is_file():
        print(f"找不到数据集配置: {data}", file=sys.stderr)
        return 1

    from ultralytics import YOLO

    model = YOLO(weights)
    model.train(
        data=str(data),
        epochs=EPOCHS,
        imgsz=IMGSZ,
        fliplr=FLIPLR,
        pose=POSE,
        close_mosaic=CLOSE_MOSAIC,
    )
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="按锁定超参微调 YOLOv8n-pose")
    parser.add_argument("--data", type=Path, default=Path("yolo_dataset/dataset.yaml"))
    parser.add_argument("--weights", default=WEIGHTS)
    parser.add_argument(
        "--train",
        action="store_true",
        help="真正开始 100 epoch 训练。省略时只打印并校验超参",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    _utf8_stdio()
    args = parse_args(argv)
    return run(args.data, args.weights, args.train)


if __name__ == "__main__":
    raise SystemExit(main())
