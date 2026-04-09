from ultralytics import YOLO

model = YOLO("runs/classify/runs/currency_visually_impaired/weights/best.pt")

model.export(
    format="tflite",
    imgsz=224,
    int8=False,
    half=True      # float16 — best for Flutter mobile
)

print("Done!")