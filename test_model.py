from ultralytics import YOLO
from PIL import Image
import os

# Load your trained model
model = YOLO("runs/classify/runs/currency_visually_impaired/weights/best.pt")

# Test images
test_images = ["qw.jpg", "er.jpg"]

for img_path in test_images:
    if os.path.exists(img_path):
        results = model.predict(img_path, imgsz=224, verbose=False)
        
        top1 = results[0].probs.top1        # top predicted class index
        top1_conf = results[0].probs.top1conf  # confidence
        names = results[0].names             # class name dict
        
        print(f"{img_path} → {names[top1]}  ({top1_conf:.2%} confidence)")
    else:
        print(f"{img_path} not found")