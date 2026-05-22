from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    # Project root = this file's parent directory's parent
    root = Path(__file__).resolve().parent.parent

    # Path to Roboflow-exported dataset YAML
    data_yaml = root / "Bike Helmet Detection.v2-more-preprocessing-augmentation.yolov8" / "data.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError(f"data.yaml not found at: {data_yaml}")

    # Choose a small YOLOv8 model; you can switch to yolov8s.pt/m/l if you have more compute
    model = YOLO("yolov8n.pt")

    # Train configuration – adjust epochs/batch/imgsz/device as needed
    # device="0" -> first GPU. Use "cpu" to force CPU.
    model.train(
        data=str(data_yaml),
        imgsz=416,
        epochs=50,
        batch=16,
        device="0",  # change to "cpu" if you don't have GPU
        project=str(root / "runs"),
        name="helmet_yolov8",
        verbose=True,
    )


if __name__ == "__main__":
    main()
