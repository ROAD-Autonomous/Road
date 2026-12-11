# models (R7DL)
COCO-pretrained Ultralytics YOLO11n, not fine-tuned. Exported 2026-11-16 KST in a separate venv (/workspace/dlenv: torch CPU + ultralytics);
the controller only needs `onnxruntime` (already in .venv).
```
/workspace/dlenv/bin/python -c "from ultralytics import YOLO; YOLO('yolo11n.pt').export(format='onnx', imgsz=[384,640], simplify=True, opset=17)"   # -> yolo11n_384x640.onnx
/workspace/dlenv/bin/python -c "from ultralytics import YOLO; YOLO('yolo11n.pt').export(format='onnx', imgsz=[192,320], simplify=True, opset=17)"   # -> yolo11n_192x320.onnx
```
sha256: 5fffc0a6…c2 (384x640), 3a2b9167…75 (192x320). License: Ultralytics YOLO11 weights are AGPL-3.0.
