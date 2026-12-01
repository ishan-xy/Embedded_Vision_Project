from pathlib import Path
import time
import cv2
import numpy as np
import onnxruntime as ort

onnx_candidates = list(Path("runs").glob("**/weights/best_int8.onnx"))
if not onnx_candidates:
    raise FileNotFoundError("Could not find best.onnx in runs/ directory.")
model_path = str(onnx_candidates[-1])
print(f"Loading ONNX Model: {model_path}")

session_options = ort.SessionOptions()
session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
session = ort.InferenceSession(model_path, session_options, providers=["CPUExecutionProvider"])

input_name = session.get_inputs()[0].name
input_shape = session.get_inputs()[0].shape
print(f"Model Input: '{input_name}', Shape: {input_shape}")

def preprocess(image_path: Path, target_size: int = 640) -> np.ndarray:
    img = cv2.imread(str(image_path))
    h, w = img.shape[:2]
    scale = min(target_size / h, target_size / w)
    nh, nw = int(h * scale), int(w * scale)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)

    canvas = np.full((target_size, target_size, 3), 114, dtype=np.uint8)
    canvas[:nh, :nw] = resized

    # HWC -> CHW, BGR -> RGB, normalize to [0, 1]
    canvas = canvas[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
    return np.expand_dims(canvas, axis=0)

sample_images = list(Path("datasets/pill_yolo/images/test").glob("*.png"))
if not sample_images:
    sample_tensor = np.zeros((1, 3, 640, 640), dtype=np.float32)
else:
    sample_tensor = preprocess(sample_images[0])

print("\nWarming up engine (10 iterations)...")
for _ in range(10):
    _ = session.run(None, {input_name: sample_tensor})

iterations = 50
latencies = []
print(f"Benchmarking inference latency over {iterations} runs...")

for _ in range(iterations):
    t0 = time.perf_counter()
    _ = session.run(None, {input_name: sample_tensor})
    t1 = time.perf_counter()
    latencies.append((t1 - t0) * 1000)

latencies = np.array(latencies)
mean_latency = float(np.mean(latencies))
p50 = float(np.percentile(latencies, 50))
p95 = float(np.percentile(latencies, 95))
fps = 1000.0 / mean_latency

print("\n" + "=" * 50)
print("📊 ONNX Runtime Embedded Benchmark (CPU):")
print(f"   Mean Latency: {mean_latency:.2f} ms")
print(f"   P50 Latency:  {p50:.2f} ms")
print(f"   P95 Latency:  {p95:.2f} ms")
print(f"   Throughput:   {fps:.1f} FPS")
print("=" * 50)
