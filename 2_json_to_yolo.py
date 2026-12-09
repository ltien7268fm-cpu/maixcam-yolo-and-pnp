#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把复核后的 X-AnyLabeling JSON 转成 YOLOv8-pose 标签，并按 8:2 划分。

每一行:
    class_id cx cy w h x0 y0 2 x1 y1 2 x2 y2 2 x3 y3 2

类别 id 固定为:
    0 方块    1 矩形图片    2 三角    3 塑料瓶

点的标签必须是 pt0 pt1 pt2 pt3，和矩形共用同一个 group_id。缺角点或类别名
对不上的目标会跳过，并写进 yolo_dataset/convert_report.txt。

用法（在项目根目录）:
    python 2_json_to_yolo.py
    python 2_json_to_yolo.py --json-dir auto_labels_json --images raw_images --out yolo_dataset
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

CLASS_NAMES = ("方块", "矩形图片", "三角", "塑料瓶")
POINT_LABELS = ("pt0", "pt1", "pt2", "pt3")
VAL_RATIO = 0.2
SEED = 42
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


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


def class_id_of(label: str) -> int | None:
    name = label.strip()
    try:
        return CLASS_NAMES.index(name)
    except ValueError:
        return None


def find_image(json_path: Path, image_path_field: str, images_dir: Path) -> Path | None:
    raw = (image_path_field or "").strip()
    candidates: list[Path] = []
    if raw:
        as_path = Path(raw)
        if as_path.is_file():
            return as_path
        candidates.append(json_path.parent / as_path)
        candidates.append(images_dir / as_path.name)
    for ext in IMAGE_EXTS:
        candidates.append(images_dir / f"{json_path.stem}{ext}")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _as_point(points: object) -> tuple[float, float] | None:
    if isinstance(points, (list, tuple)) and len(points) >= 2 and all(isinstance(v, (int, float)) for v in points[:2]):
        return float(points[0]), float(points[1])
    if not isinstance(points, list) or not points:
        return None
    first = points[0]
    if not isinstance(first, (list, tuple)) or len(first) < 2:
        return None
    return float(first[0]), float(first[1])


def _as_rect(points: object) -> tuple[float, float, float, float] | None:
    """Opposite corners, or any corner list. The box is their axis-aligned extent."""
    if not isinstance(points, list) or len(points) < 2:
        return None
    xs: list[float] = []
    ys: list[float] = []
    for point in points:
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            return None
        xs.append(float(point[0]))
        ys.append(float(point[1]))
    return min(xs), min(ys), max(xs), max(ys)


def parse_groups(shapes: object) -> tuple[dict[int, dict], list[str]]:
    """Pair each group_id's rectangle with pt0–pt3. Notes explain skipped shapes."""
    grouped: dict[int, dict] = defaultdict(
        lambda: {"label": None, "rect": None, "points": {}, "extra": []}
    )
    notes: list[str] = []
    if not isinstance(shapes, list):
        return {}, ["shapes 不是列表"]
    for shape in shapes:
        if not isinstance(shape, dict):
            notes.append("跳过非对象 shape")
            continue
        group_id = shape.get("group_id")
        if group_id is None:
            notes.append(f"跳过没有 group_id 的 {shape.get('label')!r}")
            continue
        try:
            gid = int(group_id)
        except (TypeError, ValueError):
            notes.append(f"跳过无法解析的 group_id {group_id!r}")
            continue
        kind = shape.get("shape_type")
        label = str(shape.get("label", "")).strip()
        bucket = grouped[gid]
        if kind == "rectangle":
            rect = _as_rect(shape.get("points"))
            if rect is None:
                notes.append(f"group {gid} 的矩形点无效")
                continue
            if bucket["rect"] is not None:
                bucket["extra"].append("重复矩形")
            bucket["rect"] = rect
            bucket["label"] = label
        elif kind == "point":
            point = _as_point(shape.get("points"))
            if point is None:
                notes.append(f"group {gid} 的 {label} 点无效")
                continue
            if label in bucket["points"]:
                bucket["extra"].append(f"重复 {label}")
            bucket["points"][label] = point
        else:
            notes.append(f"group {gid} 忽略 shape_type={kind!r}")
    return grouped, notes


def yolo_line(class_id: int, rect: tuple[float, float, float, float], keypoints: list[tuple[float, float]], width: int, height: int) -> str:
    xmin, ymin, xmax, ymax = rect
    cx = ((xmin + xmax) / 2.0) / width
    cy = ((ymin + ymax) / 2.0) / height
    bw = (xmax - xmin) / width
    bh = (ymax - ymin) / height

    def clamp(value: float) -> float:
        return min(1.0, max(0.0, value))

    nums = [clamp(cx), clamp(cy), clamp(bw), clamp(bh)]
    for x, y in keypoints:
        nums.extend((clamp(x / width), clamp(y / height)))
    fields = [str(class_id)]
    fields.append(f"{nums[0]:.6f}")
    fields.append(f"{nums[1]:.6f}")
    fields.append(f"{nums[2]:.6f}")
    fields.append(f"{nums[3]:.6f}")
    kpt_nums = nums[4:]
    for i in range(0, len(kpt_nums), 2):
        fields.append(f"{kpt_nums[i]:.6f}")
        fields.append(f"{kpt_nums[i + 1]:.6f}")
        fields.append("2")
    return " ".join(fields)


def objects_from_json(payload: dict, width: int, height: int) -> tuple[list[str], list[str]]:
    grouped, notes = parse_groups(payload.get("shapes"))
    lines: list[str] = []
    for gid in sorted(grouped):
        bucket = grouped[gid]
        prefix = f"group {gid}"
        if bucket["extra"]:
            notes.append(f"{prefix} 跳过: {', '.join(bucket['extra'])}")
            continue
        if bucket["rect"] is None:
            notes.append(f"{prefix} 跳过: 没有矩形")
            continue
        missing = [name for name in POINT_LABELS if name not in bucket["points"]]
        if missing:
            notes.append(f"{prefix} 跳过: 缺少 {', '.join(missing)}")
            continue
        label = bucket["label"] or ""
        class_id = class_id_of(label)
        if class_id is None:
            notes.append(f"{prefix} 跳过: 未知类别 {label!r}")
            continue
        keypoints = [bucket["points"][name] for name in POINT_LABELS]
        lines.append(yolo_line(class_id, bucket["rect"], keypoints, width, height))
    return lines, notes


def reset_output(out_dir: Path) -> None:
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        folder = out_dir / sub
        folder.mkdir(parents=True, exist_ok=True)
        for path in folder.iterdir():
            if path.is_file() and path.name != ".gitkeep":
                path.unlink()


def write_dataset_yaml(out_dir: Path) -> Path:
    names = "\n".join(f'  {i}: "{name}"' for i, name in enumerate(CLASS_NAMES))
    text = (
        "# YOLOv8-pose dataset. Generated by 2_json_to_yolo.py\n"
        f"path: {out_dir.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "\n"
        "# 4 keypoints, each stored as x y visibility\n"
        "kpt_shape: [4, 3]\n"
        "# 3_train_pose.py locks fliplr to 0, so the clockwise order is not swapped\n"
        "flip_idx: [0, 1, 2, 3]\n"
        "\n"
        "names:\n"
        f"{names}\n"
    )
    path = out_dir / "dataset.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def split_items(stems: list[str], val_ratio: float, seed: int) -> tuple[list[str], list[str]]:
    ordered = sorted(stems)
    rng = random.Random(seed)
    rng.shuffle(ordered)
    n_val = int(len(ordered) * val_ratio + 0.5)
    if len(ordered) > 1 and n_val >= len(ordered):
        n_val = len(ordered) - 1
    val = ordered[:n_val]
    train = ordered[n_val:]
    return train, val


def convert(json_dir: Path, images_dir: Path, out_dir: Path, val_ratio: float = VAL_RATIO, seed: int = SEED) -> dict:
    if not json_dir.is_dir():
        raise FileNotFoundError(f"找不到 JSON 目录: {json_dir}")
    json_files = sorted(json_dir.glob("*.json"))
    reset_output(out_dir)
    prepared: list[dict] = []
    report: list[str] = []
    for json_path in json_files:
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            report.append(f"{json_path.name}: JSON 无法解析 ({exc})")
            continue
        if not isinstance(payload, dict):
            report.append(f"{json_path.name}: 根节点不是对象")
            continue
        image_path = find_image(json_path, str(payload.get("imagePath") or ""), images_dir)
        if image_path is None:
            report.append(f"{json_path.name}: 找不到对应图片")
            continue
        image = imread(image_path)
        if image is None:
            report.append(f"{json_path.name}: 无法读取 {image_path.name}")
            continue
        height, width = image.shape[:2]
        meta_w = payload.get("imageWidth")
        meta_h = payload.get("imageHeight")
        if meta_w and meta_h and (int(meta_w) != width or int(meta_h) != height):
            report.append(
                f"{json_path.name}: JSON 尺寸 {meta_w}x{meta_h} 与图片 {width}x{height} 不一致，按图片归一化"
            )
        lines, notes = objects_from_json(payload, width, height)
        for note in notes:
            report.append(f"{json_path.name}: {note}")
        if not lines:
            report.append(f"{json_path.name}: 没有可写入的目标")
            continue
        prepared.append(
            {
                "stem": json_path.stem,
                "image": image_path,
                "lines": lines,
            }
        )

    train_stems, val_stems = split_items([item["stem"] for item in prepared], val_ratio, seed)
    train_set = set(train_stems)
    counts = {"train": 0, "val": 0, "objects": 0}
    for item in prepared:
        split = "train" if item["stem"] in train_set else "val"
        suffix = item["image"].suffix.lower()
        if suffix not in IMAGE_EXTS:
            suffix = ".png"
        dest_image = out_dir / "images" / split / f"{item['stem']}{suffix}"
        dest_label = out_dir / "labels" / split / f"{item['stem']}.txt"
        shutil.copy2(item["image"], dest_image)
        dest_label.write_text("\n".join(item["lines"]) + "\n", encoding="utf-8")
        counts[split] += 1
        counts["objects"] += len(item["lines"])

    yaml_path = write_dataset_yaml(out_dir)
    report_path = out_dir / "convert_report.txt"
    header = [
        f"json={len(json_files)}",
        f"train={counts['train']}",
        f"val={counts['val']}",
        f"objects={counts['objects']}",
        f"seed={seed}",
        f"val_ratio={val_ratio}",
        f"skipped_notes={len(report)}",
        "",
    ]
    report_path.write_text("\n".join(header + report) + ("\n" if report else ""), encoding="utf-8")
    return {
        "yaml": yaml_path,
        "report": report_path,
        "notes": report,
        **counts,
        "json": len(json_files),
    }


def run(json_dir: Path, images_dir: Path, out_dir: Path, val_ratio: float, seed: int) -> int:
    try:
        result = convert(json_dir, images_dir, out_dir, val_ratio, seed)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(f"JSON: {result['json']}")
    print(f"写入 train={result['train']}  val={result['val']}  目标={result['objects']}")
    print(f"dataset.yaml: {result['yaml']}")
    print(f"报告: {result['report']}")
    if result["notes"]:
        print("跳过 / 提示:")
        for note in result["notes"]:
            print(f"  - {note}")
    else:
        print("跳过 / 提示: （无）")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="X-AnyLabeling JSON 转 YOLOv8-pose")
    parser.add_argument("--json-dir", type=Path, default=Path("auto_labels_json"))
    parser.add_argument("--images", type=Path, default=Path("raw_images"))
    parser.add_argument("--out", type=Path, default=Path("yolo_dataset"))
    parser.add_argument("--val-ratio", type=float, default=VAL_RATIO)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    _utf8_stdio()
    args = parse_args(argv)
    return run(args.json_dir, args.images, args.out, args.val_ratio, args.seed)


if __name__ == "__main__":
    raise SystemExit(main())
