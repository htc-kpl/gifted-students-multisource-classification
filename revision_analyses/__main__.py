"""Run the supplementary analyses on separately authorized local inputs."""
import argparse
import os
import sys
from pathlib import Path

from . import binary, comparisons, continuous_scores, grade_refit, grade_source, item_check, nested
from .storage import locations
from .verify import verify


def run(options):
    data, dest, items = locations(options.input_dir, options.output_dir, options.items_dir)
    if options.jobs < 1:
        raise ValueError("Invalid worker count.")
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    binary.run(data, dest / "fixed", options.jobs)
    nested.main(data, dest, options.jobs)
    grade_refit.main(data, dest, options.jobs)
    continuous_scores.run(data, dest / "continuous")
    grade_source.compute(data, dest)
    if items is not None:
        item_check.compare(data, items, dest)
    comparisons.run(data, dest)
    verify(dest, include_items=items is not None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True, help="Five private score matrices")
    parser.add_argument("--output-dir", type=Path, required=True, help="New private output directory")
    parser.add_argument("--items-dir", type=Path, help="Optional scored item matrices")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run Python with assertions enabled.")
    if os.name == "posix":
        os.umask(0o077)
    try:
        run(args)
    except Exception as exc:
        sys.exit(f"Analysis stopped ({type(exc).__name__}). Check paths, data and package versions.")
    print("Supplementary analyses and local consistency checks complete.")


if __name__ == "__main__":
    main()
