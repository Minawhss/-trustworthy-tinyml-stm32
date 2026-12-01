# Research objective and roadmap

**Working title** — Confidence Calibration and On-Device Explanation Fidelity for INT8 Bearing Fault Diagnosis Under Bearing and Speed Shift.

The study asks how much post-quantization temperature scaling improves probability calibration under bearing and speed shift, whether a temporal top-two margin CAM better reflects the INT8 classifier's decision than standard CAM, and what each feature costs on the STM32H743ZI. The experiment will support claims tied to measured conditions and observed results.

| Phase | Implementation | Acceptance evidence |
| --- | --- | --- |
| 1 · Data protocol | Bearing-level outer CV, independent calibration, test-only 900 rpm, normalization, audit and result schema | All 17 archives audited, fold 1 tensors verified, manifest deterministic, synthetic CI passing |
| 2 · Modeling | Lightweight 1D CNN with GAP and a linear head in TensorFlow/Keras, envelope-spectrum linear baseline, bearing-grouped inner validation, FP32 and full INT8 conversion | One checkpoint and train-only representative PTQ windows per fold, aligned logits/probabilities, calibration-only temperature, per-condition and per-bearing results |
| 3 · Firmware | TFLite Micro with CMSIS-NN or equivalent verified operator path, consistent preprocessing and reference-vector parity, standard CAM and margin CAM on INT8 activations | Flash and peak RAM accounting, DWT cycle timing and physical energy measurements for all four configurations |
| 4 · Article | Summarize evaluation by bearing and speed, calibration and faithfulness results, hardware cost and variability | Reproducibility record, per-bearing distributions and worst cases, artifact/version links and empirical limitations |

Compare raw FP32, raw INT8, INT8 with its own fitted temperature, and INT8 using transferred FP32 temperature as a control. Use NLL as the primary calibration metric and report Brier, ECE with ten fixed bins, reliability diagrams, and calibration-set-defined risk/coverage thresholds. The bearing is the independent analysis unit.

On the physical board, benchmark four fixed modes using the same model and inputs: base INT8, calibration only, explanation only, and calibration plus explanation. Compare standard CAM with top-two margin CAM through temporal masking curves, explanation drift and reconstruction of the top-two logit margin. Treat any confidence-gated explanation policy as an exploratory extension. Log board and compiler settings, Flash, peak RAM, median/P95 latency and energy per window. Use a 256 ms per-window budget as a test target. Report UART, input transfer and sensor capture timing separately.

Project notes supplied for implementation were the literature review, research gap and experimental protocol report, and the companion INT8 calibration/XAI rationale. This roadmap uses their experimental questions and the detailed protocol's signal design. The [protocol guide](protocol.md) records the split-rule decision.
