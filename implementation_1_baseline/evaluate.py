from pathlib import Path
import numpy as np
from ultralytics import YOLO

TEST_IMAGES_DIR = Path("datasets/pill_yolo/images/test")
TEST_LABELS_DIR = Path("datasets/pill_yolo/labels/test")
WEIGHTS_PATH = Path("runs/segment/runs/pill_seg/weights/best.onnx")
CONF_THRESHOLD = 0.35

print(f"Loading model: {WEIGHTS_PATH}")
model = YOLO(str(WEIGHTS_PATH), task="segment")

tp = 0  # Defective pill correctly rejected
tn = 0  # Good pill correctly approved
fp = 0  # Good pill mistakenly rejected (False Alarm)
fn = 0  # Defective pill mistakenly approved (Defect Escape)

defect_breakdown = {}

image_files = sorted(list(TEST_IMAGES_DIR.glob("*.png")))
print(f"Evaluating {len(image_files)} unseen test images against Ground Truth...\n")

for img_path in image_files:
    label_path = TEST_LABELS_DIR / f"{img_path.stem}.txt"

    gt_has_defect = label_path.exists() and len(label_path.read_text().strip()) > 0
    gt_class = img_path.name.split("_")[0]  # Prefix from prepare_data (e.g. 'crack', 'good')

    if gt_class not in defect_breakdown:
        defect_breakdown[gt_class] = {"total": 0, "detected": 0}
    defect_breakdown[gt_class]["total"] += 1

    results = model.predict(source=str(img_path), conf=CONF_THRESHOLD, imgsz=640, verbose=False)
    pred_has_defect = len(results[0].boxes) > 0

    if gt_has_defect and pred_has_defect:
        tp += 1
        defect_breakdown[gt_class]["detected"] += 1
    elif not gt_has_defect and not pred_has_defect:
        tn += 1
    elif not gt_has_defect and pred_has_defect:
        fp += 1
    elif gt_has_defect and not pred_has_defect:
        fn += 1

total_samples = tp + tn + fp + fn
accuracy = (tp + tn) / total_samples
precision = tp / (tp + fp) if (tp + fp) > 0 else 0
recall = tp / (tp + fn) if (tp + fn) > 0 else 0  # Defect Catch Rate
specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
false_alarm_rate = fp / (tn + fp) if (tn + fp) > 0 else 0
escape_rate = fn / (tp + fn) if (tp + fn) > 0 else 0

print("=" * 55)
print("🏭 INDUSTRIAL QA GROUND-TRUTH EVALUATION REPORT")
print("=" * 55)
print(f"Total Test Samples:        {total_samples}")
print(f"Confusion Matrix:")
print(f"   True Positives (TP):    {tp:2d}  (Defects correctly caught)")
print(f"   True Negatives (TN):    {tn:2d}  (Clean parts passed)")
print(f"   False Positives (FP):   {fp:2d}  (False alarms / clean rejected)")
print(f"   False Negatives (FN):   {fn:2d}  (Escaped defects / missed flaws)")
print("-" * 55)
print(f"Accuracy:                  {accuracy * 100:.2f}%")
print(f"Defect Catch Rate (Recall):{recall * 100:.2f}%")
print(f"Defect Escape Rate:        {escape_rate * 100:.2f}%  (lower is better)")
print(f"False Alarm Rate:          {false_alarm_rate * 100:.2f}%  (lower is better)")
print("-" * 55)
print("Defect Detection Breakdown by Type:")
for cls_name, data in defect_breakdown.items():
    if cls_name == "good":
        continue
    caught = data["detected"]
    total = data["total"]
    pct = (caught / total * 100) if total > 0 else 0
    print(f"   • {cls_name:18s}: {caught}/{total} caught ({pct:.1f}%)")
print("=" * 55)
