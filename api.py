from fastapi import FastAPI, File, UploadFile
from ultralytics import YOLO
import shutil
import uvicorn

app = FastAPI()

model = YOLO("runs/classify/runs/currency_visually_impaired/weights/best.pt")

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Save uploaded image
    with open("temp.jpg", "wb") as f:
        shutil.copyfileobj(file.file, f)
    
    # Run prediction
    results = model.predict("temp.jpg", imgsz=224, verbose=False)
    
    top1      = results[0].probs.top1
    top1_conf = results[0].probs.top1conf.item()
    predicted = results[0].names[top1]
    
    if top1_conf > 0.92:
        return {
            "success": True,
            "note": predicted,
            "confidence": round(top1_conf, 4)
        }
    else:
        return {
            "success": False,
            "note": None,
            "confidence": round(top1_conf, 4)
        }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)