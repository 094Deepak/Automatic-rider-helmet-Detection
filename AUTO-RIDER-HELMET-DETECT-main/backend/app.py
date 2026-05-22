from pathlib import Path
from io import BytesIO

from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse
from ultralytics import YOLO
from PIL import Image
import numpy as np


root_dir = Path(__file__).resolve().parent.parent
# Found best.pt at runs/helmet_yolov82/weights/best.pt (no "detect" folder)
weights_path_default = root_dir / "runs" / "helmet_yolov82" / "weights" / "best.pt"

app = FastAPI(title="Rider Helmet Detection API")

# Allow calls from any origin (including file:// frontend)
app.add_middleware(
    CORSMiddleware,
    # Allow all origins (including file:// which appears as "null")
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


model = None


def load_model():
    global model
    if model is None:
        if not weights_path_default.exists():
            raise FileNotFoundError(
                f"Model weights not found at {weights_path_default}. "
                "Run backend/train.py first to train the model, "
                "or update weights_path_default in app.py to your .pt file."
            )
        model = YOLO(str(weights_path_default))
    return model


@app.get("/health")
async def health_check():
    """Simple health endpoint."""
    return {"status": "ok"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """Run helmet detection on an uploaded image and return annotated image + raw predictions."""
    try:
        contents = await file.read()
        image = Image.open(BytesIO(contents)).convert("RGB")
    except Exception as exc:  # noqa: BLE001
        return JSONResponse(status_code=400, content={"error": f"Invalid image: {exc}"})

    model_instance = load_model()

    # Run inference
    results = model_instance.predict(image, imgsz=416, conf=0.25)
    result = results[0]

    # Create annotated image using Ultralytics helper
    annotated = result.plot()  # returns a numpy array (BGR)
    annotated_rgb = annotated[:, :, ::-1]  # BGR -> RGB
    annotated_image = Image.fromarray(annotated_rgb)

    # Serialize annotated image to bytes
    buf = BytesIO()
    annotated_image.save(buf, format="JPEG")
    buf.seek(0)

    # Also prepare prediction metadata
    boxes = []
    if result.boxes is not None:
        for box in result.boxes:
            xyxy = box.xyxy[0].tolist()  # [x1, y1, x2, y2]
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            boxes.append({
                "xyxy": xyxy,
                "confidence": conf,
                "class_id": cls_id,
            })

    headers = {
        "X-Predictions": JSONResponse(content={"boxes": boxes}).body.decode("utf-8"),
    }

    return StreamingResponse(buf, media_type="image/jpeg", headers=headers)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
