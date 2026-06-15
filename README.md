# YOLO 简单体验 Demo

这是一个最小可用的 YOLO 目标检测 demo，适合先体验“加载模型 -> 输入图片/摄像头 -> 输出检测框”的完整流程。

默认使用轻量模型 `yolo11n.pt`。第一次运行时，`ultralytics` 会自动下载模型权重；如果网络不可用，也可以把已有的 `.pt` 模型文件放到本目录，然后在界面或命令行里填入文件名。

## 1. 准备环境

推荐在 PowerShell 里运行：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

如果 PowerShell 不允许激活虚拟环境，可以直接用虚拟环境里的 Python：

```powershell
.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\python -m pip install -r requirements.txt
```

## 2. 启动网页 Demo

```powershell
python app.py
```

浏览器打开：

```text
http://127.0.0.1:7860
```

你可以上传图片，也可以用摄像头拍照，然后点击“开始检测”。

## 3. 使用命令行 Demo

检测一张图片：

```powershell
python detect.py --source C:\path\to\image.jpg
```

使用摄像头实时检测：

```powershell
python detect.py --source 0
```

常用参数：

```powershell
python detect.py --source C:\path\to\image.jpg --conf 0.35 --model yolo11n.pt
```

- `--source`: 图片路径、视频路径，或摄像头编号，例如 `0`
- `--model`: YOLO 模型文件或模型名，默认 `yolo11n.pt`
- `--conf`: 置信度阈值，越低越容易检出，也越容易误检
- `--imgsz`: 推理尺寸，默认 `640`

命令行图片/视频检测结果会保存到 `runs/demo/predict`。

## 4. 你会看到什么

YOLO 会返回每个目标的：

- 类别名称，例如 `person`、`car`、`dog`
- 置信度，例如 `0.87`
- 检测框坐标 `box_xyxy`

网页 demo 会同时显示标注后的图片和 JSON 检测结果。
