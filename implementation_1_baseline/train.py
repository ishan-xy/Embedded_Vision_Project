import torch
from ultralytics import YOLO

device = "mps" if torch.backends.mps.is_available() else ("0" if torch.cuda.is_available() else "cpu")
print(f"Using compute device: {device}")

model = YOLO("yolo11n-seg.pt")

results = model.train(
    data="datasets/pill_yolo/dataset.yaml",
    epochs=50,
    imgsz=640,
    batch=16,
    device=device,
    project="runs",
    name="pill_seg",
    patience=15,
    deterministic=False,
    save=True,
    plots=True,

    fliplr=0.5,
    flipud=0.5,
    degrees=15.0,
)

print(f"\n✅ Training complete! Best weights saved in: runs/pill_seg/weights/best.pt")
