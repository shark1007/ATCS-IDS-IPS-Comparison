"""Populate dataset/raw with the three CIC-UNSW-NB15 reference CSVs."""

import argparse
import hashlib
import http.client
import json
import re
import shutil
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath


DATASET_DIR = Path(__file__).resolve().parent
RAW_DIR = DATASET_DIR / "raw"
LINKS_FILE = DATASET_DIR / "onedrive-links.json"
CHUNK_SIZE = 1024 * 1024

FILES = {
    "Data.csv": (
        196247534,
        "60d55f4f8f1e72bdfa2e0c1c74c03ac301bd880af321fdad1ba453950a7aa16a",
    ),
    "Label.csv": (
        895836,
        "5b2fcf31dc2d03ac6a07f8791858e55d86306f05442c3a4528bcc67301956a56",
    ),
    "CICFlowMeter_out.csv": (
        1914305081,
        "025a94239f29521e154be3a65d65268404d4c58600b66b94a4235eae87dbd8b5",
    ),
}


def missing_files():
    missing = []
    for name, (size, expected_hash) in FILES.items():
        path = RAW_DIR / name
        if not path.exists():
            missing.append(name)
            continue

        if not path.is_file() or path.stat().st_size != size:
            raise ValueError(f"dataset/raw/{name} has a different size. Move it before retrying.")
        print(f"Verifying existing {name}...", flush=True)
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected_hash:
                raise ValueError(f"dataset/raw/{name} does not match the reference. Move it before retrying.")
    return missing


def save_verified(source, name):
    size, expected_hash = FILES[name]
    digest = hashlib.sha256()
    written = 0

    with tempfile.NamedTemporaryFile(dir=RAW_DIR, suffix=".part", delete=False) as temporary:
        partial = Path(temporary.name)

    try:
        with partial.open("wb") as output:
            for chunk in iter(lambda: source.read(CHUNK_SIZE), b""):
                written += len(chunk)
                if written > size:
                    raise ValueError(f"{name} exceeds its reference size.")
                digest.update(chunk)
                output.write(chunk)

        if written != size or digest.hexdigest() != expected_hash:
            raise ValueError(f"{name} does not match the reference size and SHA-256.")

        partial.replace(RAW_DIR / name)
        print(f"Verified {name}", flush=True)
    finally:
        partial.unlink(missing_ok=True)


def open_download(url):
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("Use an HTTPS download URL without embedded login credentials.")

    request = urllib.request.Request(url, headers={"User-Agent": "ATCS-CIC-UNSW-NB15"})
    response = urllib.request.urlopen(request, timeout=60)
    if (
        urllib.parse.urlsplit(response.geturl()).scheme != "https"
        or response.headers.get_content_type() == "text/html"
    ):
        response.close()
        raise ValueError("The URL did not return a direct HTTPS download.")
    return response


def copy_from_folder(folder, names):
    if not folder.is_dir():
        raise ValueError("The source folder is unavailable.")

    for name in names:
        matches = [path for path in folder.rglob(name) if path.is_file()]
        if len(matches) != 1:
            raise ValueError(f"Expected one {name} in the source folder, found {len(matches)}.")
        print(f"Copying {name}...", flush=True)
        with matches[0].open("rb") as source:
            save_verified(source, name)


def download_zip(url, names):
    print("Downloading dataset ZIP...", flush=True)
    with tempfile.TemporaryFile(dir=RAW_DIR) as temporary:
        with open_download(url) as source:
            shutil.copyfileobj(source, temporary, length=CHUNK_SIZE)
        temporary.seek(0)

        with zipfile.ZipFile(temporary) as archive:
            entries = archive.infolist()
            for name in names:
                matches = [
                    entry for entry in entries
                    if not entry.is_dir()
                    and PurePosixPath(entry.filename.replace("\\", "/")).name == name
                ]
                if len(matches) != 1 or matches[0].file_size != FILES[name][0]:
                    raise ValueError(f"Expected one {name} with its reference size in the ZIP.")
                print(f"Extracting {name}...", flush=True)
                with archive.open(matches[0]) as source:
                    save_verified(source, name)


def download_csvs(links_file, names):
    with links_file.open(encoding="utf-8-sig") as config:
        links = json.load(config)
    if not isinstance(links, dict) or any(
        not isinstance(links.get(name), str) or not links[name].strip() for name in names
    ):
        raise ValueError("The links JSON must map each missing CSV filename to a download URL.")

    for name in names:
        print(f"Downloading {name}...", flush=True)
        with open_download(links[name].strip()) as source:
            save_verified(source, name)


def download_drive_folder(url, names):
    parsed = urllib.parse.urlsplit(url)
    if (
        parsed.scheme != "https"
        or parsed.netloc != "drive.google.com"
        or not re.fullmatch(r"/drive/(?:u/\d+/)?folders/[A-Za-z0-9_-]+/?", parsed.path)
    ):
        raise ValueError("Supply an HTTPS Google Drive folder sharing URL.")

    try:
        import gdown
        from requests.exceptions import RequestException
    except ImportError as error:
        raise ValueError("Install the Drive downloader with python -m pip install gdown==6.5.2.") from error

    options = {"quiet": True, "use_cookies": False, "timeout": (15, 60)}

    try:
        entries = gdown.download_folder(url=url, skip_download=True, **options)
        file_ids = {}
        for name in names:
            ids = [entry.id for entry in entries if Path(entry.path).name == name]
            if len(ids) != 1:
                raise ValueError(f"Expected one {name} in the Google Drive folder, found {len(ids)}.")
            file_ids[name] = ids[0]

        with tempfile.TemporaryDirectory(dir=RAW_DIR) as temporary:
            for name, file_id in file_ids.items():
                print(f"Downloading {name} from Google Drive...", flush=True)
                file_path = Path(temporary) / name
                digest = hashlib.sha256()
                gdown.download(
                    id=file_id,
                    output=str(file_path),
                    hasher=digest,
                    retries=2,
                    **options,
                )

                size, expected_hash = FILES[name]
                if not file_path.is_file() or file_path.stat().st_size != size or digest.hexdigest() != expected_hash:
                    raise ValueError(f"{name} does not match the reference size and SHA-256.")

                file_path.replace(RAW_DIR / name)
                print(f"Verified {name}", flush=True)
    except (gdown.DownloadError, gdown.FileURLRetrievalError, RequestException) as error:
        raise ValueError(
            "Google Drive could not complete the download. The folder and files must be downloadable by anyone with the link."
        ) from error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--drive-folder", help="Download the CSVs from a shared Google Drive folder.")
    source.add_argument("--source-dir", type=Path, help="Path to a local or synced dataset folder.")
    source.add_argument("--zip-url", help="Direct HTTPS download URL for a ZIP of the CSVs.")
    source.add_argument("--links-file", type=Path, help="Private JSON mapping CSV names to HTTPS URLs.")
    args = parser.parse_args()

    try:
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        names = missing_files()

        if names:
            if args.drive_folder is not None:
                download_drive_folder(args.drive_folder, names)
            elif args.source_dir is not None:
                copy_from_folder(args.source_dir, names)
            elif args.zip_url is not None:
                download_zip(args.zip_url, names)
            elif args.links_file is not None or LINKS_FILE.is_file():
                download_csvs(args.links_file or LINKS_FILE, names)
            else:
                raise ValueError("Supply a source with --drive-folder, --source-dir, --zip-url, or --links-file.")

        print("All three CSVs match the reference dataset in dataset/raw/.")
    except urllib.error.HTTPError as error:
        parser.exit(1, f"Dataset setup failed. The download server returned HTTP {error.code}.\n")
    except (urllib.error.URLError, http.client.HTTPException, TimeoutError):
        parser.exit(1, "Dataset setup failed. The download could not be completed.\n")
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        parser.exit(1, f"Dataset setup failed. {error}\n")


if __name__ == "__main__":
    main()
