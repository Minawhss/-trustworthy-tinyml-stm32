# Trustworthy TinyML on STM32

Research code for confidence calibration and on-device explanation fidelity in INT8 bearing-fault diagnosis under bearing and speed shift. The target board is STM32H743ZI.

## Phase 1 quick start

Use Python 3.11–3.13. Run these commands from the repository root in an activated virtual environment:

```shell
python -m pip install -r requirements.txt
python -m src.protocol --check
python -m unittest discover -s tests -v
python -m src.download --output data/paderborn
python -m src.prepare audit --data-root data/paderborn --check-current --report results/dataset_audit.json
python -m src.prepare fold --data-root data/paderborn --fold fold_1 --output results/fold_1
```

Data acquisition requires curl, 7-Zip with RAR support, and enough free space. The audit checks 1,360 measurement files. Fold preparation emits train, calibration and test tensors, per-window metadata and STM32-compatible preprocessing constants. The reporting module scores model outputs when predictions become available.

| Guide | Contents |
| --- | --- |
| [Protocol](docs/protocol.md) | Cohort, fold rules, speed holdout and normalization |
| [Data and verification](docs/data.md) | Acquisition, file audit, Windows, Actions and Colab |
| [Files and interfaces](docs/architecture.md) | Source modules, output contracts and STM32 handoff |
| [Reporting](docs/reporting.md) | Per-bearing metrics, CSVs and variability |
| [Roadmap](docs/roadmap.md) | Research questions and acceptance criteria for later phases |
| [Changelog](docs/changelog.md) | Phase 1 decisions and validation scope |
