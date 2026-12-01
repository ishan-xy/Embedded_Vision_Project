import shutil
from pathlib import Path
import cv2
import numpy as np
import yaml
from sklearn.model_selection import train_test_split

CATEGORY = "pill"
MVTEC_DIR = Path("MVTec_AD_Dataset") / CATEGORY
OUTPUT_DIR = Path("datasets/pill_yolo")
CLASSES = sorted([d.name for d in (MVTEC_DIR / "ground_truth").iterdir() if d.is_dir()])
CLASS_MAP = {name: idx for idx, name in enumerate(CLASSES)}


def mask_to_polygons(mask_path: Path, w: int, h: int, class_id: int) -> list[str]:
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return []
    _, binary = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    lines = []
    for c in contours:
        if len(c) < 3:
            continue
        approx = cv2.approxPolyDP(c, epsilon=1.0, closed=True)
        if len(approx) < 3:
            continue
        coords = approx.reshape(-1, 2).astype(np.float32)
        norm_coords = [f"{pt[0]/w:.6f} {pt[1]/h:.6f}" for pt in coords]
        lines.append(f"{class_id} " + " ".join(norm_coords))
    return lines


def main() -> None:
    defects = []
    for defect in CLASSES:
        for img in sorted((MVTEC_DIR / "test" / defect).glob("*.png")):
            mask = MVTEC_DIR / "ground_truth" / defect / f"{img.stem}_mask.png"
            if mask.exists():
                defects.append({"img": img, "mask": mask, "label": defect, "cls": CLASS_MAP[defect]})

    normals = []
    for folder in ["train/good", "test/good"]:
        for img in sorted((MVTEC_DIR / folder).glob("*.png")):
            normals.append({"img": img, "mask": None, "label": "good", "cls": -1})

    def_train, def_temp = train_test_split(defects, train_size=0.70, stratify=[d["label"] for d in defects], random_state=42)
    def_val, def_test = train_test_split(def_temp, train_size=0.50, stratify=[d["label"] for d in def_temp], random_state=42)

    norm_train, norm_temp = train_test_split(normals, train_size=0.70, random_state=42)
    norm_val, norm_test = train_test_split(norm_temp, train_size=0.50, random_state=42)

    splits = {
        "train": def_train + norm_train,
        "val": def_val + norm_val,
        "test": def_test + norm_test,
    }

    for split, samples in splits.items():
        img_out = OUTPUT_DIR / "images" / split
        lbl_out = OUTPUT_DIR / "labels" / split
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        for s in samples:
            prefix = s["label"]
            unique_name = f"{prefix}_{s['img'].name}"
            dest_img = img_out / unique_name
            dest_lbl = lbl_out / f"{dest_img.stem}.txt"

            shutil.copy2(s["img"], dest_img)

            if s["mask"]:
                img_data = cv2.imread(str(s["img"]))
                h, w = img_data.shape[:2]
                polys = mask_to_polygons(s["mask"], w, h, s["cls"])
                dest_lbl.write_text("\n".join(polys) + "\n" if polys else "")
            else:
                dest_lbl.write_text("")  # Empty label = normal background sample

    yaml_data = {
        "path": str(OUTPUT_DIR.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {i: name for i, name in enumerate(CLASSES)},
    }
    with open(OUTPUT_DIR / "dataset.yaml", "w") as f:
        yaml.dump(yaml_data, f, sort_keys=False)

    print(f"✅ Dataset prepared successfully at: {OUTPUT_DIR.resolve()}")
    print(f"   Train: {len(splits['train'])} | Val: {len(splits['val'])} | Test: {len(splits['test'])}")


if __name__ == "__main__":
    main()
