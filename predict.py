"""CLI inference script for the YOLO26 Traffic Sign Detection model.

Supports single images, directories, video files, and live webcam streams.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run inference with the YOLO26s Traffic Sign Detection model."
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=Path("weights/best.pt"),
        help="Path to the trained YOLO26 model weights (default: weights/best.pt).",
    )
    parser.add_argument(
        "--source",
        type=str,
        required=True,
        help="Input source: image path, directory, video file, or webcam index (e.g. '0').",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.45,
        help="Confidence threshold for detections (default: 0.45).",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.45,
        help="IoU threshold for NMS (default: 0.45).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Inference image size in pixels (default: 640).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="",
        help="Device to run on: '' (auto), '0' (CUDA GPU 0), or 'cpu'.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display live prediction window.",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Do not save annotated outputs to runs/detect/.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.weights.exists():
        raise FileNotFoundError(f"Model weights not found: {args.weights}")

    source: int | str = int(args.source) if args.source.isdigit() else args.source

    model = YOLO(str(args.weights))
    results = model.predict(
        source=source,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        device=args.device or None,
        show=args.show,
        save=not args.no_save,
        stream=isinstance(source, int) or str(source).lower().endswith((".mp4", ".avi", ".mov", ".mkv")),
    )

    total_detections = 0
    for result in results:
        boxes = result.boxes
        if boxes is not None:
            total_detections += len(boxes)

    print(f"Inference complete. Total detections: {total_detections}")


if __name__ == "__main__":
    main()
