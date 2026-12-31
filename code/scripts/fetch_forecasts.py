"""Restore the optional forecast files from release v3.0.2 or local .gz assets.

Each decompressed file must match its study's committed SHA256SUMS before
installation. Existing files are checked and never overwritten.
"""
import argparse
import gzip
import hashlib
import os
import re
import tempfile
import zlib
from http.client import HTTPException
from pathlib import Path
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
BASE_URL = "https://github.com/123456Arshia/catching-pacman-unseen-maps/releases/download/v3.0.2/"
FILES = {
    "horizon": ("forecasts.f32", 100_032_000),
    "hybrid": ("forecasts.csv", 50_056_439),
    "flow": ("forecasts.csv", 16_356_640),
}
BLOCK = 1024 * 1024


def expected_hash(target):
    manifest = target.parent / "SHA256SUMS"
    matches = [parts[0] for line in manifest.read_text(encoding="utf-8").splitlines()
               if len(parts := line.split(maxsplit=1)) == 2 and parts[1] == target.name]
    if len(matches) != 1 or not re.fullmatch("[0-9a-f]{64}", matches[0]):
        raise ValueError(f"Expected a unique SHA-256 for {target.name} in {manifest}")
    return matches[0]


def digest(stream, size, destination=None):
    checksum = hashlib.sha256()
    count = 0
    while chunk := stream.read(BLOCK):
        count += len(chunk)
        if count > size:
            raise ValueError(f"Forecast data exceeds {size:,} bytes")
        checksum.update(chunk)
        if destination is not None:
            destination.write(chunk)
    if count != size:
        raise ValueError(f"Expected {size:,} forecast bytes, got {count:,}")
    return checksum.hexdigest()


def fetch(study, from_dir=None):
    filename, size = FILES[study]
    target = ROOT / "results" / study / filename
    expected = expected_hash(target)
    if target.is_symlink():
        raise ValueError(f"Refusing to follow a symbolic link at {target}")
    if target.exists():
        with target.open("rb") as data:
            if digest(data, size) != expected:
                raise ValueError(f"SHA-256 mismatch in {target}. Existing file left unchanged.")
        print(f"Already verified {target.relative_to(ROOT)}")
        return

    asset = f"{study}-{filename}.gz"
    print(f"Reading {asset}", flush=True)
    source = (from_dir / asset).open("rb") if from_dir is not None else urlopen(BASE_URL + asset, timeout=90)
    with source, tempfile.TemporaryDirectory(dir=target.parent) as folder:
        temporary = Path(folder) / filename
        with gzip.GzipFile(fileobj=source, mode="rb") as data, temporary.open("xb") as output:
            if digest(data, size, output) != expected:
                raise ValueError(f"SHA-256 mismatch after decompressing {asset}")
        # A same-filesystem link publishes the entire verified file atomically
        # and fails safely if another process has installed the target meanwhile.
        os.link(temporary, target)
    print(f"Verified and installed {target.relative_to(ROOT)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=tuple(FILES), help="Restore one study (default all)")
    parser.add_argument("--from-dir", type=Path, help="Read release .gz files from this directory offline")
    args = parser.parse_args()
    for study in (args.study,) if args.study else FILES:
        try:
            fetch(study, args.from_dir)
        except (OSError, HTTPException, EOFError, zlib.error, ValueError) as exc:
            parser.exit(1, f"Could not restore {study} forecasts. {exc}\n")
