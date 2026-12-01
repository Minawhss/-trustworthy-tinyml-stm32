"""Score aligned test probabilities by bearing and summarize CSV results."""
import argparse
import csv
import json
import os
import tempfile
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from src.protocol import CLASSES, LABELS, read_manifest, read_protocol

PROBABILITIES = ("fp32", "int8_raw", "int8_cal")
METRICS = ("accuracy", "macro_f1", *(f"ece_{key}" for key in PROBABILITIES))
COLUMNS = ("fold", "bearing_id", "true_class", *METRICS)


def expected_calibration_error(y, probabilities, bins):
    prediction = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    groups = np.minimum((confidence * bins).astype(int), bins - 1)
    counts = np.bincount(groups, minlength=bins)
    correct = np.bincount(groups, weights=prediction == y, minlength=bins)
    total_confidence = np.bincount(groups, weights=confidence, minlength=bins)
    return float(np.abs(correct[counts > 0] - total_confidence[counts > 0]).sum() / len(y))


def bearing_macro_f1(y, prediction):
    labels = np.union1d(y, prediction)
    scores = []
    for label in labels:
        actual = y == label
        predicted = prediction == label
        scores.append(2 * np.count_nonzero(actual & predicted) / (actual.sum() + predicted.sum()))
    return float(np.mean(scores))


def score_fold(fold, metadata_path, predictions_path, condition=None):
    manifest = read_manifest()
    expected_bearings = set(manifest[f"fold_{fold}"]["test"])
    with np.load(metadata_path, allow_pickle=False) as data:
        bearings, labels, conditions = data["bearing_id"], data["y"], data["condition"]
    if (bearings.ndim != 1 or labels.shape != bearings.shape or conditions.shape != bearings.shape
            or set(bearings) != expected_bearings
            or any(label != CLASSES.index(LABELS[bearing]) for bearing, label in zip(bearings, labels))):
        raise ValueError("Metadata must be the complete, correctly labeled outer test set for this fold")
    selection = np.ones(len(labels), dtype=bool) if condition is None else conditions == condition
    if set(bearings[selection]) != expected_bearings:
        raise ValueError(f"Test data for {condition} must cover every test bearing")
    with np.load(predictions_path, allow_pickle=False) as data:
        probabilities = {key: data[key] for key in PROBABILITIES}
    for key, values in probabilities.items():
        if (values.shape != (len(labels), len(CLASSES)) or not np.isfinite(values).all()
                or (values < 0).any() or (values > 1).any()
                or not np.allclose(values.sum(axis=1), 1, rtol=0, atol=1e-6)):
            raise ValueError(f"{key}: expected one valid probability row per test window")
    bins = read_protocol()["ece_bins"]
    rows = []
    for bearing in sorted(expected_bearings):
        include = selection & (bearings == bearing)
        y = labels[include]
        prediction = probabilities["int8_raw"][include].argmax(axis=1)
        rows.append({
            "fold": fold, "bearing_id": bearing, "true_class": LABELS[bearing],
            "accuracy": float(np.mean(prediction == y)),
            "macro_f1": bearing_macro_f1(y, prediction),
            **{f"ece_{key}": expected_calibration_error(y, values[include], bins)
               for key, values in probabilities.items()},
        })
    return rows


def load_rows(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError(f"Unexpected CSV columns in {path}")
        return list(reader)


def save_fold(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fold = str(rows[0]["fold"])
    existing = load_rows(path) if path.exists() else []
    combined = [row for row in existing if row["fold"] != fold] + rows
    combined.sort(key=lambda row: (int(row["fold"]), row["bearing_id"]))
    with tempfile.TemporaryDirectory(dir=path.parent) as scratch:
        temporary = Path(scratch) / path.name
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(combined)
        os.replace(temporary, path)


def summarize(path, allow_partial=False):
    manifest = read_manifest()
    expected = {(str(fold), bearing) for fold in range(1, 6)
                for bearing in manifest[f"fold_{fold}"]["test"]}
    rows = load_rows(path)
    observed = {(row["fold"], row["bearing_id"]) for row in rows}
    if (not rows or len(observed) != len(rows) or not observed <= expected
            or (not allow_partial and observed != expected)
            or any(row["true_class"] != LABELS[row["bearing_id"]] for row in rows)):
        raise ValueError("Expected unique, correctly labeled test bearings from all five folds")
    values = defaultdict(list)
    for row in rows:
        for metric in METRICS:
            value = float(row[metric])
            if not 0 <= value <= 1:
                raise ValueError(f"{metric} must be between 0 and 1")
            values[metric].append((value, row["bearing_id"]))
    results = {}
    for metric, measured in values.items():
        scores = [value for value, _ in measured]
        worst = (max if metric.startswith("ece_") else min)(scores)
        results[metric] = {
            "mean": mean(scores), "sample_std": stdev(scores) if len(scores) > 1 else None,
            "worst_value": worst,
            "worst_bearings": sorted(bearing for value, bearing in measured if value == worst),
        }
    return {"bearings": len(rows), "metrics": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    score = commands.add_parser("score")
    score.add_argument("--fold", type=int, choices=range(1, 6), required=True)
    score.add_argument("--metadata", type=Path, required=True)
    score.add_argument("--predictions", type=Path, required=True)
    score.add_argument("--condition", required=True, choices=(
        *read_protocol()["development_conditions"], read_protocol()["heldout_condition"], "pooled"))
    score.add_argument("--output", type=Path, required=True)
    summary = commands.add_parser("summary")
    summary.add_argument("--input", type=Path, required=True)
    summary.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    try:
        if args.command == "score":
            condition = None if args.condition == "pooled" else args.condition
            rows = score_fold(args.fold, args.metadata, args.predictions, condition)
            save_fold(args.output, rows)
            print(f"Wrote {len(rows)} test-bearing rows for fold {args.fold}.")
        else:
            print(json.dumps(summarize(args.input, args.allow_partial), indent=2))
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
