from pathlib import Path
import time
import cv2
import numpy as np
from ultralytics import YOLO

ONNX_PATH = Path("runs/segment/runs/pill_seg/weights/best.onnx")
TEST_DIR = Path("datasets/pill_yolo/images/test")
OUTPUT_DIR = Path("runs/qa_inspection_output")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CONF_THRESHOLD = 0.35

print(f"Loading ONNX engine: {ONNX_PATH}")
# Passing .onnx routes execution directly to ONNX Runtime
model = YOLO(str(ONNX_PATH), task="segment")


def draw_inspection_hud(image: np.ndarray, result, latency_ms: float) -> tuple[np.ndarray, bool, list[str]]:
    hud = image.copy()
    h, w = hud.shape[:2]

    has_defect = len(result.boxes) > 0
    defect_names = []

    if has_defect:
        cv2.rectangle(hud, (0, 0), (w, 50), (0, 0, 180), -1)
        defect_names = [result.names[int(cls_id)] for cls_id in result.boxes.cls]
        status_text = f"REJECT: {', '.join(set(defect_names)).upper()}"
        cv2.putText(hud, status_text, (15, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
    else:
        cv2.rectangle(hud, (0, 0), (w, 50), (0, 140, 0), -1)
        cv2.putText(hud, "PASS: QUALITY VERIFIED", (15, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)

    cv2.rectangle(hud, (0, h - 30), (w, h), (30, 30, 30), -1)
    telemetry = f"Latency: {latency_ms:.1f}ms | FPS: {1000/latency_ms:.1f} | Engine: ONNX Runtime"
    cv2.putText(hud, telemetry, (15, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    if has_defect and result.masks is not None:
        mask_overlay = hud.copy()
        for seg in result.masks.xy:
            pts = np.int32([seg])
            cv2.fillPoly(mask_overlay, pts, (0, 0, 255))
            cv2.polylines(hud, pts, isClosed=True, color=(0, 255, 255), thickness=2)
        cv2.addWeighted(mask_overlay, 0.4, hud, 0.6, 0, hud)

    return hud, has_defect, defect_names


images = sorted(list(TEST_DIR.glob("*.png")))
print(f"Starting inspection pipeline on {len(images)} parts...\n")

total_passed = 0
total_rejected = 0

for img_file in images:
    t0 = time.perf_counter()
    results = model.predict(source=str(img_file), conf=CONF_THRESHOLD, imgsz=640, verbose=False)
    t1 = time.perf_counter()

    latency = (t1 - t0) * 1000
    res = results[0]

    raw_img = cv2.imread(str(img_file))
    annotated_img, is_rejected, defects = draw_inspection_hud(raw_img, res, latency)

    out_file = OUTPUT_DIR / f"inspected_{img_file.name}"
    cv2.imwrite(str(out_file), annotated_img)

    if is_rejected:
        total_rejected += 1
        print(f"  ❌ [REJECT] {img_file.name:28s} | Latency: {latency:4.1f}ms | Defect: {', '.join(defects)}")
    else:
        total_passed += 1
        print(f"  ✅ [PASS]   {img_file.name:28s} | Latency: {latency:4.1f}ms | Clean")

print("\n" + "=" * 55)
print("🏭 BATCH INSPECTION SUMMARY:")
print(f"   Total Parts Inspected: {len(images)}")
print(f"   Approved (Passed):     {total_passed}")
print(f"   Rejected (Defective):  {total_rejected}")
print(f"   Rejection Rate:        {(total_rejected / len(images)) * 100:.1f}%")
print(f"   Output HUD Images:     {OUTPUT_DIR.resolve()}")
print("=" * 55)
