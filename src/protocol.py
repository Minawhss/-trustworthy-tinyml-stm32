"""Canonical bearing membership and deterministic outer cross-validation."""
import argparse
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "splits_manifest.json"
PROTOCOL = ROOT / "configs" / "phase1.json"

BEARINGS = {
    "Healthy": ("K001", "K002", "K003", "K004", "K005", "K006"),
    "Outer": ("KA04", "KA15", "KA16", "KA22", "KA30"),
    "Inner": ("KI04", "KI14", "KI16", "KI17", "KI18", "KI21"),
}
CLASSES = tuple(BEARINGS)
LABELS = {bearing: label for label, ids in BEARINGS.items() for bearing in ids}
ROLES = ("train", "calib", "test")
FOLDS = tuple(f"fold_{i}" for i in range(1, 6))


def validate_manifest(manifest):
    if set(manifest) != set(FOLDS):
        raise ValueError("Expected folds 1 through 5")
    tested = Counter()
    for name in FOLDS:
        fold = manifest[name]
        if set(fold) != set(ROLES):
            raise ValueError(f"{name}: expected train, calib and test")
        membership = Counter(bearing for role in ROLES for bearing in fold[role])
        if membership != Counter(LABELS.keys()):
            raise ValueError(f"{name}: every bearing must belong to exactly one role")
        for role in ROLES:
            labels = Counter(LABELS[bearing] for bearing in fold[role])
            if set(labels) != set(CLASSES):
                raise ValueError(f"{name}/{role}: all classes required")
            if role == "calib" and set(labels.values()) != {1}:
                raise ValueError(f"{name}: calibration requires one bearing per class")
            if role == "test" and len(fold[role]) not in (3, 4):
                raise ValueError(f"{name}: expected three or four test bearings")
        tested.update(fold["test"])
    if tested != Counter(LABELS.keys()):
        raise ValueError("Every bearing must be tested exactly once")


def generate_manifest():
    from sklearn.model_selection import StratifiedKFold

    ids = list(LABELS)
    labels = list(LABELS.values())
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    manifest = {}
    for number, (remaining, test) in enumerate(splitter.split(ids, labels), start=1):
        train, calib = [], []
        for label in CLASSES:
            eligible = [ids[i] for i in remaining if labels[i] == label]
            selected = eligible[number % len(eligible)]
            calib.append(selected)
            train.extend(bearing for bearing in eligible if bearing != selected)
        manifest[f"fold_{number}"] = {
            "train": sorted(train),
            "calib": sorted(calib),
            "test": sorted(ids[i] for i in test),
        }
    validate_manifest(manifest)
    return manifest


def read_manifest(path=MANIFEST):
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_manifest(manifest)
    return manifest


def read_protocol():
    return json.loads(PROTOCOL.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=MANIFEST)
    parser.add_argument("--check", action="store_true", help="Compare against the committed manifest")
    args = parser.parse_args()
    expected = generate_manifest()
    if args.check:
        if read_manifest(args.output) != expected:
            raise SystemExit("Manifest differs from the seeded protocol")
        print("5 folds validated; all 17 bearings tested exactly once.")
    else:
        args.output.write_text(json.dumps(expected, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
