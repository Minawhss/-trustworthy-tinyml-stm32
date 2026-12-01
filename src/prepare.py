"""Audit Paderborn inputs or prepare one bearing-disjoint fold."""
import argparse
import hashlib
import json
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from src.paderborn import audit, check_content_identity, index_recordings, read_signals
from src.protocol import CLASSES, FOLDS, LABELS, ROLES, read_manifest, read_protocol


def window_signal(signal, length, stride):
    if signal.size < length:
        raise ValueError("Recording is shorter than a single window")
    return np.lib.stride_tricks.sliding_window_view(signal, length)[::stride]


class TrainStatistics:
    def __init__(self):
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0

    def update(self, windows):
        values = windows.astype(np.float64)
        count = values.size
        mean = values.mean()
        centered = values - mean
        total = self.count + count
        shift = mean - self.mean
        self.m2 += float(np.square(centered).sum() + shift**2 * self.count * count / total)
        self.mean += float(shift * count / total)
        self.count = total

    def finish(self):
        if not self.count:
            raise ValueError("Training has no samples")
        std = float(np.sqrt(self.m2 / self.count))
        if not np.isfinite(std) or std <= 0:
            raise ValueError("Training standard deviation must be positive and finite")
        return {"mean": self.mean, "std": std, "count": self.count, "ddof": 0}


def stage_role(directory, role, recordings, root, protocol, stats, fingerprints, duplicates):
    raw = directory / f"{role}.raw"
    records = []
    class_counts = Counter()
    offset = 0
    with raw.open("wb") as stream:
        for item in recordings:
            channel = protocol["channel"]
            signal = read_signals(item.path, (channel,), protocol["sample_rate_hz"])[channel]
            previous = check_content_identity(item, signal, fingerprints)
            if previous:
                if previous.condition != item.condition:
                    raise ValueError(f"Identical vibration across conditions: {previous.path} and {item.path}")
                duplicates.append({"recording": item.path.name, "matches": previous.path.name})
                continue
            windows = window_signal(signal, protocol["window_samples"], protocol["stride_samples"])
            if role == "train":
                stats.update(windows)
            windows.tofile(stream)
            size = len(windows)
            label = LABELS[item.bearing]
            records.append({
                "source": item.path.relative_to(root).as_posix(), "bearing_id": item.bearing,
                "condition": item.condition, "repetition": item.repetition, "class": label,
                "first_window": offset, "num_windows": size,
            })
            class_counts[label] += size
            offset += size
    return raw, records, dict(class_counts), offset


def write_role(directory, role, staged, config, stats):
    raw, records, class_counts, size = staged
    shape = (size, config["window_samples"], 1)
    source = np.memmap(raw, dtype=np.float32, mode="r", shape=shape)
    normalized = np.lib.format.open_memmap(directory / f"X_{role}.npy", mode="w+", dtype=np.float32, shape=shape)
    labels = np.empty(size, dtype=np.int64)
    bearings = np.empty(size, dtype="<U4")
    conditions = np.empty(size, dtype="<U11")
    for row in records:
        first = row["first_window"]
        end = first + row["num_windows"]
        centered = source[first:end].astype(np.float64) - stats["mean"]
        normalized[first:end] = centered / stats["std"]
        labels[first:end] = CLASSES.index(row["class"])
        bearings[first:end] = row["bearing_id"]
        conditions[first:end] = row["condition"]
    normalized.flush()
    del normalized, source
    raw.unlink()
    np.savez(directory / f"{role}_metadata.npz", y=labels, bearing_id=bearings, condition=conditions)
    return {"shape": list(shape), "windows_by_class": class_counts, "recordings": records}


def write_stm32_header(path, config, normalization):
    path.write_text(
        "#ifndef BEARING_PREPROCESS_H\n#define BEARING_PREPROCESS_H\n\n"
        f"#define BEARING_SAMPLE_RATE_HZ {config['sample_rate_hz']}u\n"
        f"#define BEARING_WINDOW_SAMPLES {config['window_samples']}u\n"
        f"#define BEARING_STRIDE_SAMPLES {config['stride_samples']}u\n"
        f"#define BEARING_TRAIN_MEAN {normalization['mean']:.17e}\n"
        f"#define BEARING_TRAIN_STD {normalization['std']:.17e}\n\n"
        "static inline float bearing_normalize(float x) {\n"
        "    return (float)(((double)x - BEARING_TRAIN_MEAN) / BEARING_TRAIN_STD);\n"
        "}\n\n#endif\n",
        encoding="utf-8",
    )


def prepare_fold(data_root, output, fold_name, manifest_path, config):
    output = Path(output).resolve()
    if output.exists():
        raise ValueError(f"Choose a new output directory: {output}")
    root = Path(data_root).resolve()
    fold = read_manifest(manifest_path)[fold_name]
    development = tuple(config["development_conditions"])
    test_conditions = (*development, config["heldout_condition"])
    # Complete all role assignments before decoding or windowing any recording.
    inventory = {
        role: index_recordings(root, fold[role], test_conditions if role == "test" else development,
                               config["repetitions_per_condition"])
        for role in ROLES
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    stats = TrainStatistics()
    fingerprints, duplicates = {}, []
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=output.parent) as staging:
        directory = Path(staging) / "fold"
        directory.mkdir()
        prepared = {
            role: stage_role(directory, role, inventory[role], root, config, stats, fingerprints, duplicates)
            for role in ROLES
        }
        normalization = stats.finish()
        splits = {role: write_role(directory, role, prepared[role], config, normalization) for role in ROLES}
        report = {
            "fold": fold_name,
            "manifest_sha256": hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest(),
            "bearings": fold, "class_order": CLASSES, "protocol": config,
            "normalization": normalization, "splits": splits,
            "same_bearing_duplicates_excluded": duplicates,
        }
        (directory / "preprocessing.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        write_stm32_header(directory / "bearing_preprocess.h", config, normalization)
        directory.rename(output)
    return {role: {k: v for k, v in data.items() if k != "recordings"} for role, data in splits.items()}


def main():
    from src.protocol import MANIFEST

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("audit")
    inspect.add_argument("--data-root", type=Path, required=True)
    inspect.add_argument("--check-current", action="store_true")
    inspect.add_argument("--report", type=Path)
    prepare = commands.add_parser("fold")
    prepare.add_argument("--data-root", type=Path, required=True)
    prepare.add_argument("--fold", choices=FOLDS, default="fold_1")
    prepare.add_argument("--manifest", type=Path, default=MANIFEST)
    prepare.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = read_protocol()
    try:
        if args.command == "audit":
            result = audit(args.data_root, config, args.check_current)
            if args.report:
                args.report.parent.mkdir(parents=True, exist_ok=True)
                args.report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            result = {k: v for k, v in result.items() if k != "inventory"}
        else:
            result = prepare_fold(args.data_root, args.output, args.fold, args.manifest, config)
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
