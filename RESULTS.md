
# Results: Baseline vs. Optimized

|                          | Implementation 1 (baseline)    | Implementation 2 (optimized)                |
| ------------------------ | ------------------------------ | ------------------------------------------- |
| Classes                  | 7 (fragmented defect types)    | 1 (binary: defect / clean)                  |
| Train balance            | 98 defect : 205 normal (2.1:1) | 196 defect : 205 normal (~1:1, oversampled) |
| Train resolution         | 640px (downscaled from 800)    | 800px (native)                              |
| Inference resolution     | 640px                          | 640px (same trained weights, re-exported)   |
| Catch rate (test)        | 45.5% @ conf=0.15              | 95.45% @ conf=0.12–0.30                    |
| False alarm rate (test)  | 6.8% @ conf=0.15               | 0%                                          |
| Precision (test)         | —                             | 100%                                        |
| CPU latency (ONNX, mean) | ~23ms                          | ~30.8ms                                     |
| CPU latency (P95)        | —                             | ~42.3ms                                     |
| Throughput               | ~43.5 FPS                      | ~32.5 FPS                                   |

**Takeaway:** a binary head + rebalanced training set + native-resolution training fixed recall (45.5% → 95.45%) at the cost of ~8ms latency — still well inside the 50ms CPU budget.
