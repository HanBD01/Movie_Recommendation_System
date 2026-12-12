"""
Download and verify the MovieLens Latest Small dataset into data/.

Source: https://grouplens.org/datasets/movielens/
Archive: ml-latest-small.zip
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DOWNLOAD_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
REQUIRED_FILES = ("movies.csv", "ratings.csv", "tags.csv", "links.csv")


def files_present() -> bool:
    return all((DATA_DIR / name).exists() for name in REQUIRED_FILES)


def download_and_extract() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = DATA_DIR / "ml-latest-small.zip"

    print(f"Downloading {DOWNLOAD_URL}")
    urlretrieve(DOWNLOAD_URL, zip_path)

    with zipfile.ZipFile(zip_path) as archive:
        members = {
            Path(name).name: name
            for name in archive.namelist()
            if Path(name).name in REQUIRED_FILES
        }

        missing = [name for name in REQUIRED_FILES if name not in members]
        if missing:
            raise RuntimeError(f"Archive is missing expected files: {missing}")

        for filename, member in members.items():
            target = DATA_DIR / filename
            with archive.open(member) as source, open(target, "wb") as destination:
                destination.write(source.read())
            print(f"Wrote {target}")

    zip_path.unlink(missing_ok=True)


def verify() -> None:
    print("\nVerification summary")
    print("-" * 40)

    for filename in REQUIRED_FILES:
        path = DATA_DIR / filename
        frame = pd.read_csv(path)
        print(f"{filename}: {len(frame):,} rows, columns={list(frame.columns)}")

    ratings = pd.read_csv(DATA_DIR / "ratings.csv")
    timestamps = pd.to_datetime(ratings["timestamp"], unit="s", utc=True)
    print(
        "ratings timestamp range (UTC): "
        f"{timestamps.min()} -> {timestamps.max()}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download and verify MovieLens Latest Small into data/."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if CSV files already exist.",
    )
    args = parser.parse_args()

    if files_present() and not args.force:
        print("MovieLens CSV files already found in data/.")
        print("Passing verification only. Use --force to re-download.")
    else:
        download_and_extract()

    verify()
    return 0


if __name__ == "__main__":
    sys.exit(main())
