
# Embedded Vision Defect Inspection — MVTec AD Pill

Two implementations of a lightweight YOLO11n-seg pipeline, comparing a naive baseline against a recall-optimized version.

## Implementation 1 : Baseline (`implementation_1_baseline/`)

Multiclass defect segmentation at 640px.

## Implementation 2 : Optimized (`implementation_2_optimized/main.ipynb`)

Binary defect/clean segmentation, rebalanced training set, 800px training with 640px deployment export.

## Results

See [RESULTS.md](RESULTS.md).
