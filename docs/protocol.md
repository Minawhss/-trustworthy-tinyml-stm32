# Phase 1 data protocol

## Cohort

| Class | IDs | Count |
| --- | --- | ---: |
| Healthy | K001, K002, K003, K004, K005, K006 | 6 |
| Outer | KA04, KA15, KA16, KA22, KA30 | 5 |
| Inner | KI04, KI14, KI16, KI17, KI18, KI21 | 6 |

Single-race damage labels follow the study cohort. Experimental claims apply to this cohort and the studied operating conditions.

## Split contract

Generate the root [manifest](../splits_manifest.json) with `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`. The class and within-class order come from `src/protocol.py`. For fold number `f` (1-based), take the element at `f % len(eligible)` from the eligible bearings of each class in cohort order for calibration. The rest train. The validator checks strict membership without relying on Python assertions, which optimization flags can disable.

| Role | Bearings per fold | Operating conditions | Permitted use |
| --- | ---: | --- | --- |
| Train | 10 or 11 | Three 1500 rpm conditions | Model development, nested bearing-wise validation, normalization and PTQ range estimation |
| Calibration | 3 | Three 1500 rpm conditions | Temperature fitting from frozen-model logits |
| Test | 3 or 4 | All four conditions | Outer evaluation after model and temperature are fixed |

The test set always contains all three classes, and each of the 17 bearings appears in test exactly once. Calibration bearings may recur across folds under the rotation rule.

The concise paper protocol PDF proposes taking the next entire group for calibration, which can yield four calibration bearings. Phase 1 implements Mina's explicit rule of exactly three calibration bearings. The article methods should reflect the committed manifest before any results are used.

## Operating conditions and signal processing

The main pair is `N15_M07_F10` (1500 rpm) and `N09_M07_F10` (900 rpm), both at 0.7 Nm and 1000 N. The 900 rpm condition is test-only. `N15_M01_F10` and `N15_M07_F04` are the two supplementary conditions. Keep the main pair separate in the paper metrics.

Partition recordings by bearing and role before reading signals. Select `vibration_1` by name from the MATLAB channel array. Use the documented nominal 64 kHz rate. The paper protocol sets the window and stride to 16,384 samples (256 ms, zero overlap). Drop incomplete tails per recording.

Compute one population mean and standard deviation from sample values in the training windows of each fold. Apply the resulting affine transformation with float64 intermediates and store each window as float32. The exported C inline function follows the same arithmetic. During future inner cross-validation, fit new normalization and PTQ statistics inside each inner-training partition before evaluating its inner validation set. Use the outer training statistics after model selection and refitting.

Phase 1 ends at prepared tensors, metadata, and the report interface. Model fitting and temperature optimization are Phase 2 tasks. Freeze the model and INT8 ranges before calibrating a positive temperature on the calibration-bearing logits by minimizing NLL.

## References

- [Paderborn University operating conditions](https://mb.uni-paderborn.de/kat/forschung/bearing-datacenter/operating-conditions)
- [Project methodology and experimental comparisons](roadmap.md)
