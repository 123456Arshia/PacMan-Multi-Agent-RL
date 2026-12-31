"""Restore the experiment inputs from the local archive without replacing edits."""
import argparse
import hashlib
from pathlib import Path
import sys
from zipfile import BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT.parent / "results"
ARCHIVE = RESULTS / "evidence.zip"
SHA256 = "f2490780035c3cbaac3a20a2553ef9261600427696fa05f22a5309dda41b630c"
TABLES = {
    "capture.csv": "results/controls/capture.csv",
    "contrasts.csv": "results/controls/contrasts.csv",
    "family_contrasts.csv": "results/controls/family_contrasts.csv",
    "evaders.csv": "results/controls/evaders.csv",
    "calibration.csv": "results/controls/calibration.csv",
    "known_vs_new.csv": "results/known_vs_new.csv",
    "benchmark.csv": "results/horizon/summary.csv",
}


def restore(archive, root, check_only=False):
    """Validate everything before writing a missing file. The ZIP itself is pinned."""
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError("Unexpected evidence.zip checksum. Restore it from this checkout.")
        with ZipFile(stream) as bundle:
            for target, member in TABLES.items():
                if (archive.parent / target).read_bytes() != bundle.read(member):
                    raise ValueError(f"Published {target} differs from {member} in evidence.zip")
            missing = []
            for info in bundle.infolist():
                rel = Path(info.filename)
                if (rel.is_absolute() or ".." in rel.parts or len(rel.parts) < 2
                        or rel.parts[0] not in {"results", "configs", "maps"}):
                    raise ValueError(f"Unexpected path in evidence.zip: {rel}")
                target = root / rel
                if any((root / p).is_symlink() for p in (rel, *rel.parents)):
                    raise ValueError(f"Refusing a symbolic link in {rel}")
                if not target.exists():
                    missing.append(info)
                elif not target.is_file() or target.read_bytes() != bundle.read(info):
                    raise ValueError(f"Local changes in {rel}. Preserve your copy and move it aside first.")
            if missing and check_only:
                raise ValueError(f"Missing {len(missing)} files. Run python3.11 prepare.py first.")
            for info in missing:
                target = root / info.filename
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as output:
                    output.write(bundle.read(info))
            return len(bundle.infolist()), len(missing)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true", help="verify the extracted files without writing")
    args = cli.parse_args()
    if sys.version_info < (3, 11):
        cli.error("Use Python 3.11 or later.")
    try:
        count, added = restore(ARCHIVE, ROOT, args.check)
    except (ValueError, OSError, BadZipFile, KeyError) as error:
        cli.exit(1, f"Cannot prepare the study: {error}\n")
    print(f"Verified {count} research files and {len(TABLES)} published tables. Restored {added} files.")


if __name__ == "__main__":
    main()
