from ultralytics import YOLO

model = YOLO("yolov8n-cls.pt")

results = model.train(
    data="trained_model/dataset_split",
    epochs=100,
    imgsz=224,
    batch=32,
    device='cpu',              # use 'cpu' if no GPU

    # ── Optimizer ──────────────────────────────
    optimizer="Adam",
    lr0=0.001,
    lrf=0.01,
    weight_decay=0.0005,

    # ── Color & Brightness Augmentation ────────
    hsv_h=0.03,            # wider hue shift
    hsv_s=0.9,             # strong saturation variation
    hsv_v=0.6,             # strong brightness variation (dark & bright)

    # ── Orientation (ALL directions) ───────────
    fliplr=0.5,            # horizontal flip
    flipud=0.5,            # ✅ vertical flip ON (upside down notes)
    degrees=180,           # ✅ full 360° rotation (any angle)

    # ── Position & Shape ───────────────────────
    translate=0.2,         # more shift (partial views)
    scale=0.6,             # zoom in/out (close/far from camera)
    shear=5.0,             # tilted angle shots
    perspective=0.0005,    # ✅ slight perspective warp (camera angle)

    # ── Blur & Noise (shaky hands) ─────────────
    # blur=2.0,              # ✅ random blur (shaky/unfocused camera)
    erasing=0.3,           # ✅ random erase (fingers blocking note)

    # ── Mixing ─────────────────────────────────
    mixup=0.15,            # blend images for generalization
    mosaic=0.0,            # off for classification

    # ── Regularization ─────────────────────────
    dropout=0.4,           # higher dropout since task is harder

    # ── Saving & Logging ───────────────────────
    save=True,
    save_period=5,
    project="runs",
    name="currency_visually_impaired",
    exist_ok=True,

    # ── Early Stopping ─────────────────────────
    patience=30,           # more patience since augmentation is heavy
)

print("✅ Training complete!")
print(f"Best model: runs/currency_visually_impaired/weights/best.pt")