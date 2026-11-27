# Computer Vision Project: AI Attendance System Evaluation Report

**Evaluation Date:** 2026-11-19 10:20:01
**Tolerance Distance Threshold:** 0.5

## 1. Classification Performance Metrics

| Metric | Value |
| :--- | :--- |
| **Overall Accuracy** | **100.0%** |
| **Precision** | **100.0%** |
| **Recall** | **100.0%** |
| **F1-Score** | **100.0%** |
| True Positives (TP) | 10 |
| True Negatives (TN) | 3 |
| False Positives (FP) | 0 |
| False Negatives (FN) | 0 |

## 2. Environmental Robustness Benchmark

| Testing Condition | Accuracy (%) |
| :--- | :--- |
| Standard / Optimal | 100.0% |
| Low Lighting (-40% brightness) | 70.0% |
| High Exposure (+30% brightness) | 80.0% |
| Motion Blur (Gaussian k=7) | 80.0% |
| Sensor Noise (Gaussian sigma=15) | 80.0% |

## 3. Real-Time Latency & Throughput

- **Test Resolution:** 1280x720 (HD)
- **Average Inference Latency:** 13.45 ms
- **Estimated Frame Rate:** 74.4 FPS

## 4. Key Limitations Identified

1. **Lighting Degradation:** Low light reduces contrast on facial landmarks, resulting in lower recall.
2. **Motion Blur:** Fast student movement causes edge smearing, preventing facial landmark extraction.
3. **Single Camera Field-of-View:** A fixed camera angle restricts scanning in wide lecture halls.
