from pathlib import Path
from ultralytics import YOLO

TEST_IMAGES_DIR = Path("datasets/pill_yolo/images/test")
TEST_LABELS_DIR = Path("datasets/pill_yolo/labels/test")

weights_candidates = list(Path("runs").glob("**/weights/best.onnx"))
if not weights_candidates:
    weights_candidates = list(Path("runs").glob("**/weights/best.pt"))
model_path = str(weights_candidates[-1])
print(f"Evaluating Model: {model_path}\n")

model = YOLO(model_path, task="segment")

image_files = sorted(list(TEST_IMAGES_DIR.glob("*.png")))
gt_labels = {}
for img in image_files:
    lbl_file = TEST_LABELS_DIR / f"{img.stem}.txt"
    has_defect = lbl_file.exists() and len(lbl_file.read_text().strip()) > 0
    gt_labels[img.name] = has_defect

total_defective = sum(1 for v in gt_labels.values() if v)
total_clean = sum(1 for v in gt_labels.values() if not v)

print(f"Dataset Split: {total_defective} Defective Images | {total_clean} Clean Images")
print("-" * 75)
print(f"{'Threshold':<11} | {'Caught':<10} | {'Missed':<10} | {'False Alarms':<14} | {'Catch Rate':<12}")
print("-" * 75)

thresholds = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35]

for conf in thresholds:
    tp = 0
    fn = 0
    fp = 0
    tn = 0

    for img in image_files:
        res = model.predict(source=str(img), conf=conf, imgsz=640, verbose=False)[0]
        pred_defect = len(res.boxes) > 0
        actual_defect = gt_labels[img.name]

        if actual_defect and pred_defect:
            tp += 1
        elif actual_defect and not pred_defect:
            fn += 1
        elif not actual_defect and pred_defect:
            fp += 1
        else:
            tn += 1

    catch_rate = (tp / total_defective) * 100 if total_defective else 0
    false_alarm_rate = (fp / total_clean) * 100 if total_clean else 0

    print(f"{conf:<11.2f} | {tp:<10d} | {fn:<10d} | {fp:<4d} ({false_alarm_rate:4.1f}%) | {catch_rate:5.1f}%")

print("=" * 75)
