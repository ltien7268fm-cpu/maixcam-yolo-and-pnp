#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从原始图像批量提取 4 个顺时针角点，写出 X-AnyLabeling JSON 和可视化图。

角点顺序固定为 0 左上、1 右上、2 右下、3 左下。关键点标签固定为 pt0–pt3。
矩形标签默认是「方块」，按拍摄批次用 --label 改成下面四个类别之一：

    方块  矩形图片  三角  塑料瓶

用法（在项目根目录）:
    python 1_auto_label.py
    python 1_auto_label.py --label 矩形图片
    python 1_auto_label.py --input raw_images --json-out auto_labels_json --vis-out debug_vis
    python 1_auto_label.py --mode hsv --label 三角
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# 阈值集中在这里。实拍对不上时只改这一段。
# ---------------------------------------------------------------------------

# canny: 边缘，适合目标和背景对比明显的画面（默认）。
# hsv:   颜色分割。下面的 HSV 上下限是占位值（偏红示例），不是实拍标定。
#        真实物体颜色未知时保持 MODE = "canny"，拿到实拍后再改 HSV_LOWER / HSV_UPPER。
MODE = "canny"

MIN_AREA = 800
MAX_AREA = 2_000_000

BLUR_KSIZE = 5
CANNY_LOW = 50
CANNY_HIGH = 150

HSV_LOWER = (0, 80, 80)
HSV_UPPER = (10, 255, 255)

# approxPolyDP 的 epsilon = APPROX_EPSILON * 轮廓周长。
APPROX_EPSILON = 0.02
# 第一次拟合顶点数落在这个闭区间、但又不是合格凸四边形时，用最小外接矩形兜底，并列入复核。
FALLBACK_MIN_VERTICES = 3
FALLBACK_MAX_VERTICES = 8

# 外接矩形在四个角点之外再扩的像素（任务书要求 2~4）。
BBOX_PAD = 3

SUBPIX_WIN = 5
SUBPIX_ITERS = 30
SUBPIX_EPS = 0.01

# 同一张图上重叠过高的候选只留面积更大的一个。
NMS_IOU = 0.5

# 写入 rectangle.label。可用 --label 覆盖。必须是四个类别名之一，转换脚本才认。
LABEL = "方块"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

CLASS_NAMES = ("方块", "矩形图片", "三角", "塑料瓶")


def _utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8")
        except (OSError, ValueError):
            pass


def imread(path: Path) -> np.ndarray | None:
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite(path: Path, image: np.ndarray) -> None:
    suffix = path.suffix.lower() if path.suffix else ".png"
    if suffix not in {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}:
        suffix = ".png"
    ok, buf = cv2.imencode(suffix, image)
    if not ok:
        raise RuntimeError(f"无法写出图像: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    buf.tofile(str(path))


def list_images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(
        p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )


def signed_area(points: np.ndarray) -> float:
    """Image-coordinate shoelace. Positive means clockwise (y grows downward)."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def order_corners(points: np.ndarray) -> np.ndarray:
    """Order 4 corners as TL, TR, BR, BL, clockwise in image coordinates.

    Polar-sort around the centroid, rotate the minimum x+y point to index 0
    (ties break toward smaller x, then smaller y), then flip the winding if
    the loop is counter-clockwise.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(4, 2)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    pts = pts[np.argsort(angles, kind="mergesort")]
    start = int(np.lexsort((pts[:, 1], pts[:, 0], pts[:, 0] + pts[:, 1]))[0])
    pts = np.roll(pts, -start, axis=0)
    if signed_area(pts) < 0:
        pts = np.vstack([pts[0], pts[1:][::-1]])
    return np.ascontiguousarray(pts, dtype=np.float32)


def segment(image: np.ndarray, mode: str) -> np.ndarray:
    if mode == "hsv":
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(
            hsv, np.array(HSV_LOWER, dtype=np.uint8), np.array(HSV_UPPER, dtype=np.uint8)
        )
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        return mask

    if mode != "canny":
        raise ValueError(f"MODE 只能是 canny 或 hsv，当前是 {mode!r}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    ksize = BLUR_KSIZE if BLUR_KSIZE % 2 == 1 else BLUR_KSIZE + 1
    blurred = cv2.GaussianBlur(gray, (ksize, ksize), 0)
    edges = cv2.Canny(blurred, CANNY_LOW, CANNY_HIGH)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    return cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)


def _quad_from_approx(approx: np.ndarray) -> np.ndarray | None:
    if len(approx) != 4:
        return None
    if not cv2.isContourConvex(approx):
        return None
    return approx.reshape(4, 2).astype(np.float32)


def fit_quad(contour: np.ndarray) -> tuple[np.ndarray, bool] | None:
    """Return (4 points, needs_review) or None when the contour is not quad-like."""
    peri = cv2.arcLength(contour, True)
    if peri <= 1.0:
        return None
    base = APPROX_EPSILON * peri
    first = cv2.approxPolyDP(contour, base, True)
    first_n = len(first)
    exact = _quad_from_approx(first)
    if exact is not None:
        return exact, False

    tweaked = None
    for scale in (1.5, 2.0, 3.0, 4.0):
        approx = cv2.approxPolyDP(contour, base * scale, True)
        quad = _quad_from_approx(approx)
        if quad is not None:
            tweaked = quad
            break
        if len(approx) < 4:
            break
    if tweaked is not None:
        return tweaked, True

    if FALLBACK_MIN_VERTICES <= first_n <= FALLBACK_MAX_VERTICES:
        box = cv2.boxPoints(cv2.minAreaRect(contour)).astype(np.float32)
        return box, True
    return None


def refine_corners(gray: np.ndarray, points: np.ndarray) -> np.ndarray:
    h, w = gray.shape[:2]
    margin = float(SUBPIX_WIN + 2)
    refined = np.asarray(points, dtype=np.float32).reshape(4, 2).copy()
    if w <= margin * 2 + 2 or h <= margin * 2 + 2:
        return refined
    refined[:, 0] = np.clip(refined[:, 0], margin, w - 1 - margin)
    refined[:, 1] = np.clip(refined[:, 1], margin, h - 1 - margin)
    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        SUBPIX_ITERS,
        SUBPIX_EPS,
    )
    try:
        out = cv2.cornerSubPix(
            gray,
            refined.reshape(-1, 1, 2),
            (SUBPIX_WIN, SUBPIX_WIN),
            (-1, -1),
            criteria,
        )
    except cv2.error:
        return refined
    return out.reshape(4, 2).astype(np.float32)


def clip_points(points: np.ndarray, width: int, height: int) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2).copy()
    pts[:, 0] = np.clip(pts[:, 0], 0, max(width - 1, 0))
    pts[:, 1] = np.clip(pts[:, 1], 0, max(height - 1, 0))
    return pts


def expanded_bbox(points: np.ndarray, width: int, height: int, pad: int = BBOX_PAD) -> tuple[float, float, float, float]:
    pts = np.asarray(points, dtype=np.float64).reshape(4, 2)
    xmin = max(0.0, float(pts[:, 0].min()) - pad)
    ymin = max(0.0, float(pts[:, 1].min()) - pad)
    xmax = min(float(max(width - 1, 0)), float(pts[:, 0].max()) + pad)
    ymax = min(float(max(height - 1, 0)), float(pts[:, 1].max()) + pad)
    return xmin, ymin, xmax, ymax


def _bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    if union <= 0:
        return 0.0
    return inter / union


def detect_quads(image: np.ndarray, mode: str) -> list[dict]:
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    binary = segment(image, mode)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    image_area = float(height * width)
    area_cap = min(float(MAX_AREA), 0.9 * image_area)
    found: list[dict] = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < MIN_AREA or area > area_cap:
            continue
        fitted = fit_quad(contour)
        if fitted is None:
            continue
        raw_pts, needs_review = fitted
        refined = refine_corners(gray, raw_pts)
        corners = clip_points(order_corners(refined), width, height)
        if abs(signed_area(corners)) * 2 < MIN_AREA:
            continue
        bbox = expanded_bbox(corners, width, height, BBOX_PAD)
        found.append(
            {
                "corners": corners,
                "bbox": bbox,
                "needs_review": needs_review,
                "area": area,
            }
        )
    found.sort(key=lambda item: item["area"], reverse=True)
    kept: list[dict] = []
    for item in found:
        if any(_bbox_iou(item["bbox"], prev["bbox"]) >= NMS_IOU for prev in kept):
            continue
        kept.append(item)
    kept.sort(key=lambda item: (item["bbox"][1], item["bbox"][0]))
    return kept


def _xy(point: np.ndarray) -> list[float]:
    return [round(float(point[0]), 4), round(float(point[1]), 4)]


def build_labelme(image_path: str, width: int, height: int, detections: list[dict], label: str) -> dict:
    shapes: list[dict] = []
    for index, det in enumerate(detections, start=1):
        xmin, ymin, xmax, ymax = det["bbox"]
        group_id = index
        shapes.append(
            {
                "label": label,
                "score": None,
                "points": [
                    [round(xmin, 4), round(ymin, 4)],
                    [round(xmax, 4), round(ymax, 4)],
                ],
                "group_id": group_id,
                "description": "",
                "difficult": False,
                "shape_type": "rectangle",
                "flags": {},
                "attributes": {},
                "kie_linking": [],
            }
        )
        for kpt_i, corner in enumerate(det["corners"]):
            shapes.append(
                {
                    "label": f"pt{kpt_i}",
                    "score": None,
                    "points": [_xy(corner)],
                    "group_id": group_id,
                    "description": "",
                    "difficult": False,
                    "shape_type": "point",
                    "flags": {},
                    "attributes": {},
                    "kie_linking": [],
                }
            )
    return {
        "version": "2.5.0",
        "flags": {},
        "shapes": shapes,
        "imagePath": image_path,
        "imageData": None,
        "imageHeight": int(height),
        "imageWidth": int(width),
    }


def draw_debug(image: np.ndarray, detections: list[dict]) -> np.ndarray:
    vis = image.copy()
    for det in detections:
        xmin, ymin, xmax, ymax = det["bbox"]
        cv2.rectangle(
            vis,
            (int(round(xmin)), int(round(ymin))),
            (int(round(xmax)), int(round(ymax))),
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        corners = np.asarray(det["corners"], dtype=np.float64)
        center = corners.mean(axis=0)
        poly = np.round(corners).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(vis, [poly], True, (0, 255, 0), 1, cv2.LINE_AA)
        for i, (x, y) in enumerate(corners):
            center_xy = (int(round(x)), int(round(y)))
            cv2.circle(vis, center_xy, 5, (0, 0, 255), -1, cv2.LINE_AA)
            direction = np.array([x, y], dtype=np.float64) - center
            norm = float(np.linalg.norm(direction))
            if norm < 1e-6:
                direction = np.array([12.0, -12.0])
            else:
                direction = direction / norm * 16.0
            org = (int(round(x + direction[0])), int(round(y + direction[1])))
            cv2.putText(
                vis, str(i), org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA
            )
            cv2.putText(
                vis, str(i), org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA
            )
    return vis


def image_path_for_json(image_path: Path, json_out: Path) -> str:
    """Path stored in imagePath, relative to the JSON directory when that is possible."""
    try:
        rel = os.path.relpath(image_path.resolve(), json_out.resolve())
    except ValueError:
        rel = image_path.name
    return Path(rel).as_posix()


def process_image(
    image_path: Path,
    json_out: Path,
    vis_out: Path,
    mode: str,
    label: str,
) -> dict:
    image = imread(image_path)
    if image is None:
        raise RuntimeError(f"无法读取图像: {image_path}")
    height, width = image.shape[:2]
    detections = detect_quads(image, mode)
    payload = build_labelme(image_path_for_json(image_path, json_out), width, height, detections, label)
    json_out.mkdir(parents=True, exist_ok=True)
    json_path = json_out / f"{image_path.stem}.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    vis_out.mkdir(parents=True, exist_ok=True)
    imwrite(vis_out / f"{image_path.stem}.png", draw_debug(image, detections))
    return {
        "image": image_path.name,
        "count": len(detections),
        "needs_review": any(det["needs_review"] for det in detections),
        "json": json_path,
    }


def _print_names(title: str, names: list[str]) -> None:
    print(f"{title} ({len(names)}):")
    if not names:
        print("  （无）")
        return
    for name in names:
        print(f"  - {name}")


def run(input_dir: Path, json_out: Path, vis_out: Path, mode: str, label: str) -> int:
    if label not in CLASS_NAMES:
        known = "、".join(CLASS_NAMES)
        print(f"未知类别 {label!r}。只能是: {known}", file=sys.stderr)
        return 1
    if not input_dir.is_dir():
        print(f"找不到输入目录: {input_dir}", file=sys.stderr)
        return 1
    images = list_images(input_dir)
    if not images:
        print(f"没有找到图片: {input_dir}")
        return 0

    print(f"MODE={mode}  LABEL={label}  PAD={BBOX_PAD}  图片={len(images)}")
    success = 0
    empty: list[str] = []
    review: list[str] = []
    for image_path in images:
        result = process_image(image_path, json_out, vis_out, mode, label)
        if result["count"] == 0:
            empty.append(result["image"])
            print(f"[empty]  {result['image']}")
            continue
        success += 1
        if result["needs_review"]:
            review.append(result["image"])
            print(f"[review] {result['image']}  目标={result['count']}")
        else:
            print(f"[ok]     {result['image']}  目标={result['count']}")

    print()
    print(f"成功标注: {success} 张")
    _print_names("未检测到目标", empty)
    _print_names("需重点复核", review)
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="批量提取 4 角点并写出 X-AnyLabeling JSON")
    parser.add_argument("--input", type=Path, default=Path("raw_images"), help="原始图像目录")
    parser.add_argument("--json-out", type=Path, default=Path("auto_labels_json"), help="JSON 输出目录")
    parser.add_argument("--vis-out", type=Path, default=Path("debug_vis"), help="可视化输出目录")
    parser.add_argument("--mode", choices=("canny", "hsv"), default=MODE, help="分割方式，默认用文件顶部 MODE")
    parser.add_argument("--label", default=LABEL, help="rectangle 类别名，默认用文件顶部 LABEL")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    _utf8_stdio()
    args = parse_args(argv)
    return run(args.input, args.json_out, args.vis_out, args.mode, args.label)


if __name__ == "__main__":
    raise SystemExit(main())
