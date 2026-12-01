"""Index official recordings and validate MATLAB channels by name."""
import hashlib
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.protocol import LABELS

FILENAME = re.compile(r"(?P<condition>N\d+_M\d+_F\d+)_(?P<bearing>K[A-Z]?\d{2,3})_(?P<repeat>\d+)\.mat", re.I)
CURRENT_CHANNELS = ("phase_current_1", "phase_current_2")
MIN_RECORD_SECONDS = 3.9
MAX_RECORD_SECONDS = 4.1


@dataclass(frozen=True)
class Recording:
    bearing: str
    condition: str
    repetition: int
    path: Path


def index_recordings(root, bearings, conditions, repetitions):
    root = Path(root)
    if not root.is_dir():
        raise ValueError(f"Data directory not found: {root}")
    expected = {
        (bearing, condition, repeat)
        for bearing in bearings
        for condition in conditions
        for repeat in range(1, repetitions + 1)
    }
    found = {}
    for path in sorted(root.rglob("*.mat")):
        match = FILENAME.fullmatch(path.name)
        if not match:
            continue
        bearing, condition, repeat = match["bearing"].upper(), match["condition"].upper(), int(match["repeat"])
        if bearing not in bearings or condition not in conditions:
            continue
        key = bearing, condition, repeat
        if key not in expected:
            raise ValueError(f"Unexpected repetition: {path}")
        if key in found:
            raise ValueError(f"Duplicate recording identity: {found[key]} and {path}")
        found[key] = path
    missing = sorted(expected - found.keys())
    if missing:
        preview = ", ".join(f"{c}_{b}_{r}" for b, c, r in missing[:8])
        raise ValueError(f"{len(missing)} expected recording(s) missing under {root}: {preview}")
    return [Recording(*key, path=found[key]) for key in sorted(found)]


def read_signals(path, channel_names, sample_rate):
    from scipy.io import loadmat

    try:
        mat = loadmat(path, squeeze_me=True, struct_as_record=False)
        roots = [item for key, item in mat.items() if not key.startswith("__")]
        if len(roots) != 1 or not hasattr(roots[0], "Y"):
            raise ValueError("expected one MATLAB root with named channels in Y")
        channels = defaultdict(list)
        for channel in np.ravel(roots[0].Y):
            channels[str(channel.Name).strip().lower()].append(channel.Data)
        signals = {}
        for name in channel_names:
            if len(channels[name]) != 1:
                raise ValueError(f"expected exactly one {name} channel")
            raw = np.asarray(channels[name][0])
            if raw.ndim != 1 or raw.dtype.kind not in "iuf":
                raise ValueError(f"{name} is not a real numeric vector")
            if not sample_rate * MIN_RECORD_SECONDS <= raw.size <= sample_rate * MAX_RECORD_SECONDS:
                raise ValueError(f"{name} has unexpected length: {raw.size}")
            signal = np.asarray(raw, dtype=np.float32)
            if not np.isfinite(signal).all():
                raise ValueError(f"{name} contains non-finite values")
            signals[name] = signal
        return signals
    except Exception as error:
        raise ValueError(f"{path}: {error}") from error


def check_content_identity(recording, signal, fingerprints):
    digest = hashlib.sha256(signal.astype("<f4", copy=False)).hexdigest()
    previous = fingerprints.setdefault(digest, recording)
    if previous.bearing != recording.bearing:
        raise ValueError(f"Identical vibration across bearings: {previous.path} and {recording.path}")
    return previous if previous != recording else None


def audit(root, protocol, check_current=False):
    channel = protocol["channel"]
    channels = (channel, *CURRENT_CHANNELS) if check_current else (channel,)
    conditions = (*protocol["development_conditions"], protocol["heldout_condition"])
    recordings = index_recordings(root, LABELS, conditions, protocol["repetitions_per_condition"])
    fingerprints = {}
    duplicates = []
    lengths = defaultdict(list)
    for recording in recordings:
        signals = read_signals(recording.path, channels, protocol["sample_rate_hz"])
        signal = signals[channel]
        lengths[(recording.bearing, recording.condition)].append(signal.size)
        previous = check_content_identity(recording, signal, fingerprints)
        if previous:
            duplicates.append({"recording": recording.path.name, "matches": previous.path.name})
    return {
        "recordings": len(recordings),
        "channels_checked": channels,
        "nominal_vibration_sample_rate_hz": protocol["sample_rate_hz"],
        "same_bearing_duplicate_signals": duplicates,
        "inventory": [
            {"bearing_id": bearing, "condition": condition, "recordings": len(sizes),
             "min_vibration_samples": min(sizes), "max_vibration_samples": max(sizes)}
            for (bearing, condition), sizes in sorted(lengths.items())
        ],
    }
