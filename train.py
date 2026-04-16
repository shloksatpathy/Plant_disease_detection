from ultralytics import YOLO
import torch

if __name__ == "__main__":
    torch.multiprocessing.freeze_support()  # important on Windows

    model = YOLO("yolov8n.pt")
    model.train(
        data="data.yaml",
        imgsz=640,
        epochs=50,
        workers=8  # or default
    )