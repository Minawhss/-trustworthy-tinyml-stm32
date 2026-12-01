# Contributing to Trustworthy TinyML on STM32

## Proposed division of Phase 2 and Phase 3 work

Use the [research roadmap](docs/roadmap.md) and [data protocol](docs/protocol.md) when planning changes. Mina and Amir should confirm the work packages and aim for an approximately balanced share of substantive deliverables.

| Proposed lead | Work package | Reviewable evidence |
| --- | --- | --- |
| Mina (electronics) | Specify sensor and signal conditions and define the STM32H743ZI benchmark protocol for all four firmware configurations. | Acquisition assumptions, board configuration, measurement procedure, and acceptance criteria. |
| Amir (software) | Implement and test the envelope-spectrum baseline, 1D CNN, and reproducible training and evaluation pipeline. | Tests, run configuration, per-bearing and per-condition results, and artifact identifiers. |
| Mina (electronics) | Validate firmware and desktop reference-vector parity and run on-board latency, memory, and energy measurements. | Raw board logs, test-vector IDs, Flash and peak RAM accounting, median and P95 latency, and energy per window. |
| Amir (software) | Implement and test full INT8 conversion, temperature scaling, and the CAM evaluation and reporting pipeline. | Quantization settings, calibration and test separation, fidelity checks, and reproducible evaluation outputs. |

## Pull requests and contribution records

- Scope each PR to one deliverable. Its author should commit and open the PR from their own GitHub account. Include the purpose, changes, validation, and links to evidence.
- Have the other contributor review the PR. Record experimental and design decisions with the person who made them and a link to the supporting evidence.
- Credit a co-author only when they substantively contributed to that change and have confirmed the attribution. Use PR reviews and linked research records to credit review, experiment design, and measurements.
- Compare the scope and evidence of completed work packages at each milestone to keep responsibilities balanced.
