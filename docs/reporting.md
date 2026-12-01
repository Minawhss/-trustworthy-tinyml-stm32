# Bearing-level results

One row corresponds to one outer-test bearing for a chosen operating condition. Accumulate all five outer folds in the same CSV for that condition. Use distinct CSVs for 1500 rpm, 900 rpm, and each supplementary condition. A pooled CSV is available as an explicitly labeled supplementary run.

| Column | Meaning |
| --- | --- |
| `fold` | Outer fold number, 1–5 |
| `bearing_id`, `true_class` | Held-out physical unit and cohort label |
| `accuracy` | Fraction of correct INT8-raw window predictions within the bearing |
| `macro_f1` | Mean per-class F1 over the union of observed true and predicted labels for INT8 raw within the bearing |
| `ece_fp32`, `ece_int8_raw`, `ece_int8_cal` | Top-label ECE for the respective probabilities, ten equal-width confidence bins |

Within a bearing the true label is constant. If predicted labels include other classes, those classes contribute zero F1. A perfectly predicted bearing scores 1. Report fixed-three-class macro F1 separately when aggregating all test windows for the article. Positive scalar temperature preserves class order, so the report uses raw INT8 classifications for accuracy and F1.

Save `fp32`, `int8_raw`, and `int8_cal` probability arrays in one NPZ. Each array must have shape `[test_windows, 3]` in canonical class order. Rows must follow the order of `X_test.npy` and `test_metadata.npz`, including when reporting one condition.

```shell
python -m src.reporting score --fold 1 --metadata results/fold_1/test_metadata.npz --predictions results/fold_1/predictions.npz --condition N15_M07_F10 --output results/N15_M07_F10/per_bearing_results.csv
python -m src.reporting summary --input results/N15_M07_F10/per_bearing_results.csv --allow-partial
```

Write folds to each CSV sequentially. Recomputing a fold replaces its rows. Drop `--allow-partial` for the final report to require all 17 unique bearings. The summary reports the equally weighted bearing mean, sample standard deviation, and all tied worst bearings. For accuracy and F1 the worst value is the minimum. For ECE it is the maximum. A box plot can be constructed from the CSV for each condition and metric when real predictions are available.
