from pathlib import Path
from onnxruntime.quantization import quantize_dynamic, QuantType

onnx_candidates = list(Path("runs").glob("**/weights/best.onnx"))
if not onnx_candidates:
    raise FileNotFoundError("Could not find best.onnx.")
input_model = onnx_candidates[-1]
output_model = input_model.parent / "best_int8.onnx"

print(f"Input Model:  {input_model}")
print(f"Output Model: {output_model}")

print("\nQuantizing weights to INT8...")
quantize_dynamic(
    model_input=str(input_model),
    model_output=str(output_model),
    weight_type=QuantType.QUInt8,
)

orig_size = input_model.stat().st_size / (1024 * 1024)
quant_size = output_model.stat().st_size / (1024 * 1024)

print("\n" + "=" * 50)
print("✅ Quantization Complete!")
print(f"   FP32 Model Size: {orig_size:.2f} MB")
print(f"   INT8 Model Size: {quant_size:.2f} MB")
print(f"   Compression:     {(1 - quant_size/orig_size)*100:.1f}% reduction")
print("=" * 50)
