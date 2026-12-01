# Files and interfaces

| Path | Purpose |
| --- | --- |
| `configs/phase1.json` | Fixed acquisition conditions, window sizes, channel and ECE bins |
| `splits_manifest.json` | Canonical five-fold bearing assignments |
| `src/protocol.py` | Seeded generator and strict manifest validation |
| `src/download.py` | Source acquisition, archive hashes and extraction |
| `src/paderborn.py` | Inventory, channel named lookup and decoded-signal integrity checks |
| `src/prepare.py` | Split assignment, segmentation, train-only statistics and artifact export |
| `src/reporting.py` | Per-bearing CSV and summary |
| `tests/test_phase1.py` | Protocol, MAT reader, preprocessing and metric checks |
| `.github/workflows/phase1.yml` | CI and real-data acceptance run |
| `notebooks/phase1_colab.ipynb` | Interactive runner using the same Python modules |
| `results/per_bearing_results.csv` | Stable CSV schema |

## Preprocessed fold

| Output | Contract |
| --- | --- |
| `X_train.npy`, `X_calib.npy`, `X_test.npy` | C-layout float32 `[windows, samples, 1]`; load with `np.load(path, mmap_mode="r")` |
| `{train,calib,test}_metadata.npz` | Aligned `y` (int64 class index), `bearing_id` and `condition` (Unicode) |
| `preprocessing.json` | Cohort, manifest SHA-256, normalized tensor shapes, class counts, train statistics and per-recording source/window ranges |
| `bearing_preprocess.h` | Fold-specific scalar constants and matching C normalization function |

Class indices are `0 = Healthy`, `1 = Outer`, `2 = Inner`. The row order of each tensor matches its metadata. Each provenance record identifies the first window and count used from a source file. Test rows retain both bearing and condition for grouping. Fold output is staged on disk and moved to its destination after all files have been built.

The STM32 integration should use the header from the same fold as the model, then apply the TFLite model's input quantization parameters. Compare normalized and quantized reference inputs between PC and firmware before profiling. Track fold identity, manifest hash, test-vector IDs and the model checksum together in the firmware experiment record.
