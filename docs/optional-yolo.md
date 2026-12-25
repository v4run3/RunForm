# Optional YOLO research pipeline

MediaPipe remains the FastAPI application's default. YOLO is retained as a separate offline research implementation in runform.pipeline and runform.detection.detector. It loads Ultralytics only when inference is requested. Importing the app or constructing the adapter does not require Ultralytics.

Install the optional environment from the repository root with `python -m pip install -r requirements-yolo.txt`. Use an isolated environment when comparing backends. The existing yolov8n-pose.pt file and configs/default.yaml are retained unchanged.

```python
from runform.config import load_config
from runform.pipeline import RunFormPipeline

config = load_config("configs/default.yaml")
config["detection"]["model"] = "yolov8n-pose.pt"
pipeline = RunFormPipeline(config=config)
report = pipeline.analyze_video("path/to/local-running-video.mp4")
```

This explicitly selects the offline YOLO pipeline and does not switch FastAPI routes. Use an existing local weight file to avoid a first-inference download. Legacy research feedback and model outputs are unvalidated and must not be interpreted as injury predictions. Backend outputs have different landmark conventions and require compatible definitions before comparison.
