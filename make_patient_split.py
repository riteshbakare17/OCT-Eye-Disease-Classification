"""Create dataset/{train,val,test} with a PATIENT-LEVEL validation split.

Why? The public OCT dataset comes with a very small validation folder (a few dozen
images), which is too small to monitor training. Splitting images at random would
put near-identical scans of the same patient into both train and validation, making
validation look better than it really is. This script moves WHOLE PATIENTS into
validation instead (patient ID is part of each filename: DISEASE-<id>-<number>.jpeg).

Usage:
    python make_patient_split.py --source "C:/Downloads/OCT2017" --output dataset
    python make_patient_split.py --source OCT2017 --output dataset --val-fraction 0.1 --mode copy

The source folder must contain train/ and test/ (and optionally val/), each with
CNV, DME, DRUSEN, NORMAL. The original test folder is kept unchanged as the test set.
"""
from __future__ import annotations

import argparse
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import config
from validate_dataset import PATIENT_PATTERN


def _files(folder: Path):
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir()
                  if p.is_file() and p.suffix.lower() in config.ALLOWED_EXTENSIONS)


def _transfer(files, destination: Path, mode: str) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for path in files:
        target = destination / path.name
        if mode == "move":
            shutil.move(str(path), target)
        else:
            shutil.copy2(path, target)


def group_by_patient(files, class_name: str):
    """Return ({patient key: [files]}, number of files without a patient ID)."""
    groups = defaultdict(list)
    unparsed = 0
    for path in files:
        match = PATIENT_PATTERN.match(path.name)
        if match:
            groups[f"patient:{match.group(2)}"].append(path)
        else:
            unparsed += 1
            groups[f"file:{class_name}:{path.name}"].append(path)  # its own "patient"
    return groups, unparsed


def choose_validation_keys(groups, total_files: int, val_fraction: float, rng: random.Random):
    """Pick whole patients (in random order) until the validation share is reached."""
    keys = sorted(groups)
    rng.shuffle(keys)
    chosen, count = set(), 0
    for key in keys:
        if count >= val_fraction * total_files:
            break
        chosen.add(key)
        count += len(groups[key])
    return chosen


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Build dataset/ with a patient-level validation split.")
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, default=config.DATASET_DIR)
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--mode", choices=["copy", "move"], default="copy",
                   help="copy keeps the download intact (needs disk space); move is faster")
    p.add_argument("--seed", type=int, default=config.SEED)
    args = p.parse_args(argv)

    if not 0 < args.val_fraction < 0.5:
        print("ERROR: --val-fraction must be between 0 and 0.5")
        return 1
    if args.source.resolve() == args.output.resolve():
        print("ERROR: --source and --output must be different folders")
        return 1
    if (args.output / "train").exists():
        print(f"ERROR: {args.output / 'train'} already exists. Choose an empty output folder.")
        return 1
    for name in config.CLASS_NAMES:
        if not _files(args.source / "train" / name) or not _files(args.source / "test" / name):
            print(f"ERROR: expected images in {args.source}/train/{name} and {args.source}/test/{name}")
            return 1

    rng = random.Random(args.seed)
    pools, grouped = {}, {}
    val_keys = set()
    for name in config.CLASS_NAMES:
        pools[name] = _files(args.source / "train" / name) + _files(args.source / "val" / name)
        grouped[name], unparsed = group_by_patient(pools[name], name)
        if unparsed:
            print(f"WARNING: {unparsed} files in {name} have no patient ID in the filename; "
                  "patient-level separation is not guaranteed for them.")
        val_keys |= choose_validation_keys(grouped[name], len(pools[name]),
                                           args.val_fraction, rng)

    # A patient ID chosen for validation goes to validation in EVERY class, so the
    # same ID can never sit in both train and validation.
    summary = {}
    for name in config.CLASS_NAMES:
        train, val = [], []
        for key, files in grouped[name].items():
            (val if key in val_keys else train).extend(files)
        _transfer(train, args.output / "train" / name, args.mode)
        _transfer(val, args.output / "val" / name, args.mode)
        test_files = _files(args.source / "test" / name)
        _transfer(test_files, args.output / "test" / name, args.mode)
        summary[name] = (len(train), len(val), len(test_files))

    print("\nCreated dataset (train / val / test images per class):")
    for name, (a, b, c) in summary.items():
        print(f"  {name:<7} {a:>7} {b:>6} {c:>6}")
    print("Next: python validate_dataset.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
