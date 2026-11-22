"""Download GeoNames dump files (pinned Internet Archive snapshots by default)."""

import argparse
import sys
from pathlib import Path

from lemb_bench.geonames import (
    DEFAULT_DATA_DIR,
    DEFAULT_SUBSETS,
    SnapshotError,
    check_pinned,
    fetch,
    load_snapshots,
    pin,
    required_files,
    subset_file,
)


def subset(value: str) -> str:
    try:
        subset_file(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--subsets",
        nargs="+",
        type=subset,
        default=list(DEFAULT_SUBSETS),
        metavar="SUBSET",
        help="country codes (PL CZ ...) or allCountries, cities500, cities1000, cities5000, "
        "cities15000, no-country (default: PL)",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="files go to DATA_DIR/raw (default: data/geonames)",
    )
    parser.add_argument(
        "--source",
        choices=("archive", "geonames"),
        default="archive",
        help="archive: pinned snapshots, SHA-256 verified (default); "
        "geonames: today's files from download.geonames.org (not reproducible)",
    )
    parser.add_argument(
        "--pin",
        action="store_true",
        help="pin the newest Internet Archive capture of every requested file that has no "
        "snapshot yet (updates lemb_bench/geonames_snapshots.json)",
    )
    parser.add_argument("--force", action="store_true", help="download again even if up to date")
    args = parser.parse_args()

    if args.pin and args.source != "archive":
        parser.error("--pin only works with --source archive")

    raw_dir = args.data_dir / "raw"
    names = required_files(args.subsets)
    try:
        if args.source == "archive" and not args.pin:
            check_pinned(names, load_snapshots())
        pinned = pin(names, raw_dir) if args.pin else []
        for name in names:
            fetch(name, raw_dir, source=args.source, force=args.force)
    except SnapshotError as error:
        sys.exit(f"error: {error}")
    print(f"GeoNames files are in {raw_dir}")
    if pinned:
        print(f"Pinned {', '.join(pinned)} in lemb_bench/geonames_snapshots.json; "
              "commit that file so others download the same snapshots.")


if __name__ == "__main__":
    main()
