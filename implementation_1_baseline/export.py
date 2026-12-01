from pathlib import Path
from ultralytics import YOLO

weights_candidates = [p for p in Path("runs").rglob("best.pt") if p.parent.parent.name == "pill_seg"]
if not weights_candidates:
    raise FileNotFoundError("Could not find best.pt for the pill_seg baseline run.")
weights_path = sorted(weights_candidates, key=lambda p: p.stat().st_mtime)[-1]  
print(f"Exporting model from: {weights_path}")

model = YOLO(weights_path)

exported_path = model.export(
    format="onnx",
    imgsz=640,
    dynamic=False,     # Fixed shapes are much faster on embedded accelerators
    simplify=True,
    opset=17,
)

print(f"\n✅ ONNX Export complete: {exported_path}")

pt_size = weights_path.stat().st_size / (1024 * 1024)
onnx_file = Path(exported_path)
onnx_size = onnx_file.stat().st_size / (1024 * 1024)
print(f"   PyTorch model size: {pt_size:.2f} MB")
print(f"   ONNX model size:    {onnx_size:.2f} MB")
