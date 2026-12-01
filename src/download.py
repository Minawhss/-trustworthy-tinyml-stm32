"""Download the 17 official Paderborn archives and extract their MATLAB files."""
import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from src.protocol import LABELS, read_protocol
from src.paderborn import index_recordings

SOURCE = "https://groups.uni-paderborn.de/kat/BearingDataCenter/"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download_bearing(root, bearing, extractor, curl, protocol):
    target = root / bearing
    conditions = (*protocol["development_conditions"], protocol["heldout_condition"])
    repeats = protocol["repetitions_per_condition"]
    if target.exists():
        index_recordings(target, (bearing,), conditions, repeats)
        print(f"{bearing}: existing complete inventory", flush=True)
        return
    with tempfile.TemporaryDirectory(prefix=f".{bearing}-", dir=root) as scratch:
        temp = Path(scratch)
        archive = temp / f"{bearing}.rar"
        url = f"{SOURCE}{archive.name}"
        subprocess.run([curl, "--fail", "--location", "--silent", "--show-error", "--retry", "3",
                        "--connect-timeout", "30", "--max-time", "600", "--output", str(archive), url],
                       check=True)
        extracted = temp / "files"
        extracted.mkdir()
        subprocess.run([extractor, "e", str(archive), "*.mat", "-r", f"-o{extracted}", "-y", "-bso0", "-bsp0"],
                       check=True, stdin=subprocess.DEVNULL)
        recordings = index_recordings(extracted, (bearing,), conditions, repeats)
        if any(item.path.is_symlink() or not item.path.is_file() for item in recordings):
            raise ValueError(f"{bearing}: expected only regular MATLAB files")
        provenance = {"source": url, "archive_sha256": sha256(archive), "recordings": len(recordings)}
        (extracted / "download.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
        extracted.rename(target)
        print(f"{bearing}: extracted {len(recordings)} recordings", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    parser.add_argument("--7z", dest="extractor", default="7z")
    args = parser.parse_args()
    extractor = shutil.which(args.extractor)
    curl = shutil.which("curl")
    if not extractor or not curl:
        parser.error("Install curl and an archive extractor with RAR support (7z), or pass --7z PATH")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    config = read_protocol()
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            pending = [pool.submit(download_bearing, root, bearing, extractor, curl, config) for bearing in LABELS]
            for task in pending:
                task.result()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
