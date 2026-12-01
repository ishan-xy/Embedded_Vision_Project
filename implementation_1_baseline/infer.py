from pathlib import Path
import time
from ultralytics import YOLO

weights_candidates = [p for p in Path("runs").rglob("best.pt") if p.parent.parent.name == "pill_seg"]
if not weights_candidates:
    raise FileNotFoundError("Could not find best.pt for the pill_seg baseline run.")
weights_path = sorted(weights_candidates, key=lambda p: p.stat().st_mtime)[-1]
print(f"Loading weights: {weights_path}")

model = YOLO(weights_path)

test_images_dir = Path("datasets/pill_yolo/images/test")
output_dir = Path("runs/infer_results")
output_dir.mkdir(parents=True, exist_ok=True)

test_images = sorted(list(test_images_dir.glob("*.png")))
print(f"Running inference on {len(test_images)} test images...")

passed = 0
rejected = 0
start_time = time.perf_counter()

for img_path in test_images:
    # conf=0.35 confidence threshold filters out weak false alarms
    results = model.predict(source=str(img_path), conf=0.35, imgsz=640, verbose=False)
    result = results[0]

    out_file = output_dir / img_path.name
    result.save(filename=str(out_file))

    has_defect = len(result.boxes) > 0
    if has_defect:
        rejected += 1
        defect_classes = [result.names[int(cls_id)] for cls_id in result.boxes.cls]
        print(f"  [REJECT] {img_path.name:30s} -> Detected: {', '.join(defect_classes)}")
    else:
        passed += 1
        print(f"  [PASS]   {img_path.name:30s} -> Clean")

total_time = (time.perf_counter() - start_time) * 1000
avg_time = total_time / len(test_images)

print("\n" + "=" * 50)
print(f"✅ Inspection Results:")
print(f"   Total Tested:   {len(test_images)}")
print(f"   Pills Passed:   {passed}")
print(f"   Pills Rejected: {rejected}")
print(f"   Avg Latency:    {avg_time:.2f} ms / image ({1000 / avg_time:.1f} FPS)")
print(f"   Visual overlays saved in: {output_dir.resolve()}")
print("=" * 50)
