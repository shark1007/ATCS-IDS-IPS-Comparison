"""Verify the eight CIC-IDS2017 CSVs, optionally downloading missing files."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from urllib.parse import quote
from urllib.request import urlopen


DATASET = Path(__file__).resolve().parent


def verify(path, expected, filename):
    if path.stat().st_size == expected["bytes"]:
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() == expected["sha256"]:
                return
    raise ValueError(f"Size or SHA-256 mismatch for {filename}")


def download(url, target, expected):
    # Keep partial downloads outside the CSV glob used by the pipeline.
    with tempfile.TemporaryDirectory(prefix=".download-", dir=target.parent) as folder:
        partial = Path(folder) / target.name
        with urlopen(url, timeout=60) as response, partial.open("wb") as output:
            shutil.copyfileobj(response, output, length=1024 * 1024)
        verify(partial, expected, target.name)
        partial.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="download missing CSVs from the pinned mirror")
    args = parser.parse_args()

    manifest = json.loads((DATASET / "raw_manifest.json").read_text(encoding="utf-8"))
    raw = DATASET / "raw"
    files = manifest["files"]
    raw.mkdir(exist_ok=True)
    extra = sorted(path.name for path in raw.glob("*.csv") if path.name not in files)
    if extra:
        parser.exit(1, "Move unexpected CSVs out of dataset/raw: " + ", ".join(extra) + "\n")

    for filename, expected in files.items():
        path = raw / filename
        try:
            if path.exists():
                verify(path, expected, filename)
            elif args.download:
                print(f"Downloading {filename}...", flush=True)
                download(manifest["mirror"] + quote(filename), path, expected)
            else:
                raise FileNotFoundError(f"Missing {filename}")
        except (OSError, ValueError) as error:
            parser.exit(
                1,
                f"{error}\nPlace the original CSV in {raw}, or rerun with --download for missing files.\n",
            )
        print(f"Verified {filename}")

    print(f"All {len(files)} CSVs match the reference dataset.")


if __name__ == "__main__":
    main()
