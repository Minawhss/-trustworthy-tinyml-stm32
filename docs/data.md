# Acquisition and verification

## Official source

The [Paderborn University archive index](https://groups.uni-paderborn.de/kat/BearingDataCenter/) contains one RAR per bearing. The selected 17 archives total approximately 2.7 GB of transfer. Allow at least 12 GB free for extraction, fold staging and output. Keep raw data and tensors outside Git. For reuse, follow the [Bearing DataCenter attribution and CC BY-NC 4.0 terms](https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter).

Cite Lessmeier, C.; Kimotho, J. K.; Zimmer, D.; Sextro, W. (2016). *Condition Monitoring of Bearing Damage in Electromechanical Drive Systems by Using Motor Current Signals: A Benchmark Data Set for Data-Driven Classification.* PHM Society European Conference, Bilbao, Spain. Data from the Chair of Design and Drive Technology, Paderborn University.

## Windows or Linux

Install Python 3.11–3.13, curl and a 7-Zip build with RAR support. Create a virtual environment, then install `requirements.txt`. On Windows, an external drive can hold the recordings and results.

```powershell
python -m src.download --output E:\tinyml\paderborn --7z 'C:\Program Files\7-Zip\7z.exe'
python -m src.prepare audit --data-root E:\tinyml\paderborn --check-current --report E:\tinyml\results\dataset_audit.json
python -m src.prepare fold --data-root E:\tinyml\paderborn --fold fold_1 --output E:\tinyml\results\fold_1
```

On Linux, use an installed `7zz`/RAR-enabled `7z` and Linux paths. The downloader extracts each archive into a staging directory and publishes its bearing directory only after checking all expected filenames. Each bearing directory produced by the downloader includes the archive SHA-256 and source URL. Complete existing directories are reused. Existing manually extracted data can be indexed directly, including nested folders. Use a new output path for each fold preparation run.

The strict inventory expects repetitions 1–20 for each of 17 bearings × 4 conditions (1,360 files). The audit reads every vibration channel and optionally both motor current channels. It rejects missing files, duplicate recording identities, invalid numeric vectors, invalid lengths and identical decoded vibration across bearing IDs. Same-bearing content duplicates are recorded in the audit and, for the same condition, counted once during fold preparation. Any identical signal from two conditions in a prepared role is rejected. The nominal sample rate is taken from the acquisition specification.

## Online execution

The [GitHub Actions workflow](../.github/workflows/phase1.yml) runs dependency-backed tests on pushes and pull requests. On the default branch, choose **Actions → Phase 1 verification → Run workflow** to also download the official cohort, run the audit, and preprocess fold 1. The published workflow artifact contains the inventory, archive hashes, preprocessing metadata and C header.

[Open the Phase 1 notebook in Colab](https://colab.research.google.com/github/Minawhss/-trustworthy-tinyml-stm32/blob/main/notebooks/phase1_colab.ipynb) once the repository contains it, or upload [the notebook](../notebooks/phase1_colab.ipynb) and supply the project files to the runtime. Choose CPU and run cells top to bottom. A fresh runtime can download the cohort directly from the university. If rerunning preparation, specify a fresh output path. [Colab runtime and file documentation](https://research.google.com/colaboratory/faq.html)
