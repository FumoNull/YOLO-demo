from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from runtime_env import configure_runtime

configure_runtime()

import cv2
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a small YOLO detection demo.")
    parser.add_argument("--source", required=True, help="Image/video path or webcam index, for example 0.")
    parser.add_argument("--model", default="yolo11n.pt", help="YOLO model name or local .pt path.")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    parser.add_argument("--iou", type=float, default=0.45, help="IoU threshold for NMS.")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size.")
    parser.add_argument("--output", default="runs/demo", help="Output directory for saved predictions.")
    return parser.parse_args()


def maybe_camera(source: str) -> int | None:
    try:
        return int(source)
    except ValueError:
        return None


def detections_to_json(result: Any) -> str:
    detections: list[dict[str, Any]] = []
    names = result.names

    if result.boxes is not None:
        for box in result.boxes:
            class_id = int(box.cls.item())
            detections.append(
                {
                    "label": names.get(class_id, str(class_id)),
                    "confidence": round(float(box.conf.item()), 3),
                    "box_xyxy": [round(float(value), 1) for value in box.xyxy[0].tolist()],
                }
            )

    return json.dumps(detections, ensure_ascii=False, indent=2)


def run_camera(model: YOLO, camera_index: int, conf: float, iou: float, imgsz: int) -> None:
    capture = cv2.VideoCapture(camera_index)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open webcam index {camera_index}.")

    print("Press q to stop.")
    while True:
        ok, frame = capture.read()
        if not ok:
            break

        results = model.predict(source=frame, conf=conf, iou=iou, imgsz=imgsz, verbose=False)
        annotated = results[0].plot()
        cv2.imshow("YOLO demo", annotated)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    capture.release()
    cv2.destroyAllWindows()


def run_file(model: YOLO, source: str, conf: float, iou: float, imgsz: int, output: str) -> None:
    source_path = Path(source)
    if not source_path.exists():
        raise FileNotFoundError(f"Source file does not exist: {source_path}")

    output_dir = Path(output).resolve()
    results = model.predict(
        source=str(source_path),
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        save=True,
        project=str(output_dir),
        name="predict",
        exist_ok=True,
    )

    print(f"Saved annotated output to: {output_dir / 'predict'}")
    if len(results) == 1:
        print(detections_to_json(results[0]))


def main() -> None:
    args = parse_args()
    model = YOLO(args.model)

    camera_index = maybe_camera(args.source)
    if camera_index is not None:
        run_camera(model, camera_index, args.conf, args.iou, args.imgsz)
    else:
        run_file(model, args.source, args.conf, args.iou, args.imgsz, args.output)


if __name__ == "__main__":
    main()
