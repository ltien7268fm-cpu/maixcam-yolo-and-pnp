#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""相机固定在机械臂上时，估算物体到镜头的距离。

机械臂不动，不做位姿，不做分类。距离用已标定的 fy：

    Z = fy * 真实高度毫米 / 像素高度

画面给不出毫米，所以高度先用下面的常见占位值。后期改成实测，不要把占位值当成验收尺寸。
距离一律打印，不按 30 cm 截断，留给后面的程序判断。

用法（在项目根目录）:
    python 4_range_fixed.py --self-check
    python 4_range_fixed.py --pixels 148
    python 4_range_fixed.py --label 方块 --pixels 80
    python 4_range_fixed.py --height-mm 200 --pixels 148
    python 4_range_fixed.py --image frame.jpg
    python 4_range_fixed.py --board calib_01.jpg
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# 固定相机。fy 来自 320×224 的棋盘格标定，重投影误差 2.38 像素。
# 只改物体真实高度。不要改 fy，除非重新标定。
# ---------------------------------------------------------------------------

FY = 221.75037965
IMAGE_WIDTH = 320
IMAGE_HEIGHT = 224

# 占位高度，单位毫米。后期按实拍物体改掉。
# 塑料瓶取 550 ml 矿泉水的常见参考瓶高，不是这一只瓶子的实测。
# 方块、矩形图片、三角没有实测，数字只为让脚本能跑。
PLACEHOLDER_HEIGHT_MM = {
    "方块": 40.0,
    "矩形图片": 100.0,
    "三角": 80.0,
    "塑料瓶": 220.0,
}
DEFAULT_LABEL = "塑料瓶"

# 棋盘格相邻内角点的真实间距。仅 --board 使用。这格已量过，是 20 mm。
BOARD_SQUARE_MM = 20.0


def lens_distance_mm(real_height_mm: float, pixel_height: float, fy: float = FY) -> dict:
    """由已知真实高度和像素高度估计镜头距离。单位毫米。"""
    if real_height_mm <= 0 or pixel_height <= 0:
        raise ValueError("真实高度和像素高度都必须大于 0")
    distance = fy * float(real_height_mm) / float(pixel_height)
    return {
        "distance_mm": distance,
        "distance_cm": distance / 10.0,
        "height_mm": float(real_height_mm),
    }


def pixel_height_of_largest_blob(image_bgr: np.ndarray) -> float:
    """取对比最明显的最大外轮廓的外接框高度，当作物体像素高度。"""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("画面里没有可用轮廓")
    contour = max(contours, key=cv2.contourArea)
    _x, _y, _w, height = cv2.boundingRect(contour)
    if height <= 0:
        raise ValueError("轮廓高度为 0")
    return float(height)


def board_square_pixels(image_bgr: np.ndarray) -> float:
    """棋盘格相邻内角点的像素间距中位数。对应真实 20 mm。"""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
    corners = None
    for pattern in ((9, 6), (6, 9)):
        ok, found = cv2.findChessboardCorners(gray, pattern, flags)
        if ok:
            corners = found
            break
    if corners is None:
        raise ValueError("这张图里没有找到 9×6 内角点")
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    pts = corners.reshape(-1, 2)
    nearest = []
    for i, point in enumerate(pts):
        delta = pts - point
        dist = np.hypot(delta[:, 0], delta[:, 1])
        dist[i] = np.inf
        nearest.append(float(dist.min()))
    spacing = float(np.median(nearest))
    if spacing <= 0:
        raise ValueError("角点间距为 0")
    return spacing


def _print_result(result: dict) -> None:
    print(
        f"{result['distance_mm']:.1f} mm"
        f"  ({result['distance_cm']:.2f} cm)"
        f"  height {result['height_mm']:.0f} mm"
    )


def self_check() -> None:
    near = lens_distance_mm(200.0, 148.0)
    expected = FY * 200.0 / 148.0
    if abs(near["distance_mm"] - expected) > 1e-6:
        raise SystemExit("self-check failed: 200 mm / 148 px")
    far = lens_distance_mm(100.0, 40.0)
    if abs(far["distance_mm"] - FY * 100.0 / 40.0) > 1e-6:
        raise SystemExit("self-check failed: 100 mm / 40 px")
    if DEFAULT_LABEL not in PLACEHOLDER_HEIGHT_MM:
        raise SystemExit("self-check failed: default label")
    try:
        lens_distance_mm(0, 10)
    except ValueError:
        pass
    else:
        raise SystemExit("self-check failed: zero height")
    print("self-check ok")
    _print_result(near)
    _print_result(far)


def main() -> int:
    parser = argparse.ArgumentParser(description="固定相机，估算物体到镜头的距离")
    parser.add_argument(
        "--label",
        default=DEFAULT_LABEL,
        choices=sorted(PLACEHOLDER_HEIGHT_MM),
        help="使用占位高度。后期改为实测后再改表。",
    )
    parser.add_argument("--height-mm", type=float, help="覆盖占位高度，毫米")
    parser.add_argument("--pixels", type=float, help="物体在画面中的像素高度")
    parser.add_argument("--image", type=Path, help="用最大轮廓的框高当作像素高度")
    parser.add_argument("--board", type=Path, help="用棋盘格 20 mm 间距估计距离")
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()

    if args.self_check:
        self_check()
        return 0

    if args.board is not None:
        image = cv2.imread(str(args.board))
        if image is None:
            print(f"读不到图片: {args.board}", file=sys.stderr)
            return 1
        pixels = board_square_pixels(image)
        result = lens_distance_mm(BOARD_SQUARE_MM, pixels)
        print(f"square {pixels:.2f} px = {BOARD_SQUARE_MM:.0f} mm")
        _print_result(result)
        return 0

    height_mm = args.height_mm
    if height_mm is None:
        height_mm = PLACEHOLDER_HEIGHT_MM[args.label]
        print(f"placeholder {args.label} {height_mm:.0f} mm")

    if args.pixels is not None:
        pixels = args.pixels
    elif args.image is not None:
        image = cv2.imread(str(args.image))
        if image is None:
            print(f"读不到图片: {args.image}", file=sys.stderr)
            return 1
        pixels = pixel_height_of_largest_blob(image)
        print(f"blob height {pixels:.1f} px")
    else:
        print("需要 --pixels 或 --image", file=sys.stderr)
        return 1

    _print_result(lens_distance_mm(height_mm, pixels))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
