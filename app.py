from __future__ import annotations

import json
import os
from functools import lru_cache
from typing import Any

from runtime_env import configure_runtime

configure_runtime()

import gradio as gr
import numpy as np
from PIL import Image
from ultralytics import YOLO


DEFAULT_MODEL = os.getenv("YOLO_MODEL", "yolo11n.pt")


@lru_cache(maxsize=4)
def load_model(model_name: str) -> YOLO:
    return YOLO(model_name)


def format_detections(result: Any) -> str:
    detections: list[dict[str, Any]] = []
    names = result.names

    if result.boxes is not None:
        for box in result.boxes:
            class_id = int(box.cls.item())
            label = names.get(class_id, str(class_id))
            detections.append(
                {
                    "label": label,
                    "confidence": round(float(box.conf.item()), 3),
                    "box_xyxy": [round(float(value), 1) for value in box.xyxy[0].tolist()],
                }
            )

    if not detections:
        return "未检测到目标。可以尝试降低 confidence，或换一张包含常见物体的图片。"

    return json.dumps(detections, ensure_ascii=False, indent=2)


def predict(
    image: Image.Image | np.ndarray | None,
    model_name: str,
    confidence: float,
    iou: float,
    image_size: int,
) -> tuple[np.ndarray | None, str]:
    if image is None:
        return None, "请先上传图片，或用摄像头拍一张。"

    selected_model = (model_name or DEFAULT_MODEL).strip()
    model = load_model(selected_model)

    if isinstance(image, Image.Image):
        image_array = np.array(image.convert("RGB"))
    else:
        image_array = image

    results = model.predict(
        source=image_array,
        conf=confidence,
        iou=iou,
        imgsz=image_size,
        verbose=False,
    )
    result = results[0]

    annotated_bgr = result.plot()
    annotated_rgb = annotated_bgr[:, :, ::-1]
    return annotated_rgb, format_detections(result)


with gr.Blocks(title="YOLO Demo") as demo:
    gr.Markdown("# YOLO 目标检测 Demo\n上传图片或用摄像头拍照，然后点击“开始检测”。")

    with gr.Row():
        with gr.Column():
            input_image = gr.Image(
                label="输入图片",
                sources=["upload", "webcam"],
                type="pil",
            )
            model_input = gr.Textbox(label="模型文件", value=DEFAULT_MODEL)

            with gr.Row():
                confidence_input = gr.Slider(
                    label="confidence",
                    minimum=0.05,
                    maximum=0.95,
                    value=0.25,
                    step=0.05,
                )
                iou_input = gr.Slider(
                    label="IoU",
                    minimum=0.10,
                    maximum=0.90,
                    value=0.45,
                    step=0.05,
                )

            image_size_input = gr.Dropdown(
                label="image size",
                choices=[320, 480, 640, 960, 1280],
                value=640,
            )
            detect_button = gr.Button("开始检测", variant="primary")

        with gr.Column():
            output_image = gr.Image(label="检测结果", type="numpy")
            output_json = gr.Code(label="检测结果 JSON", language="json")

    detect_button.click(
        fn=predict,
        inputs=[
            input_image,
            model_input,
            confidence_input,
            iou_input,
            image_size_input,
        ],
        outputs=[output_image, output_json],
    )


if __name__ == "__main__":
    demo.launch(
        server_name=os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"),
        server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
    )
