"""Check that the dataset folder is correct BEFORE training.

Usage (from the project folder):
    python validate_dataset.py                      # structure, counts, patient overlap
    python validate_dataset.py --check-images       # also open every image (slow)
    python validate_dataset.py --check-duplicates   # also find identical files (slow)

What it checks
  * dataset/train|val|test each exist and contain CNV, DME, DRUSEN, NORMAL
  * no class folder is empty, no unexpected class folders
  * (optional) unreadable / corrupt images
  * patient-level leakage: filenames of this dataset look like
    DISEASE-<patientID>-<imageNumber>.jpeg, so we can see whether the same
    patient appears in more than one split
  * (optional) byte-identical files shared between splits

Exit code is 1 if a fatal problem is found, otherwise 0.
This script does not need TensorFlow.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
from collections import defaultdict
from pathlib import Path

import config
from utils_io import save_json  # tiny TensorFlow-free helper

PATIENT_PATTERN = re.compile(r"^([A-Za-z]+)-(\d+)-(\d+)\.[A-Za-z]+$")


def _image_files(folder: Path):
    return sorted(p for p in folder.iterdir()
                  if p.is_file() and p.suffix.lower() in config.ALLOWED_EXTENSIONS)


def check_structure(data_dir: Path) -> dict:
    """Verify folders and count images. Returns a report dictionary."""
    report = {"errors": [], "warnings": [], "counts": {}}
    if not data_dir.is_dir():
        report["errors"].append(f"Dataset folder not found: {data_dir}")
        return report

    for split in config.SPLITS:
        split_dir = data_dir / split
        report["counts"][split] = {}
        if not split_dir.is_dir():
            report["errors"].append(f"Missing split folder: {split_dir}")
            continue
        existing = {p.name for p in split_dir.iterdir() if p.is_dir()}
        for extra in sorted(existing - set(config.CLASS_NAMES)):
            report["warnings"].append(f"{split}/{extra} is not an expected class and is ignored")
        for name in config.CLASS_NAMES:
            class_dir = split_dir / name
            if not class_dir.is_dir():
                report["errors"].append(f"Missing class folder: {class_dir}")
                report["counts"][split][name] = 0
                continue
            count = len(_image_files(class_dir))
            report["counts"][split][name] = count
            if count == 0:
                report["errors"].append(f"Class folder is empty: {class_dir}")
    return report


def check_unreadable(data_dir: Path) -> list[str]:
    """Open every image with Pillow and return the paths that fail."""
    from PIL import Image
    bad = []
    for split in config.SPLITS:
        for name in config.CLASS_NAMES:
            folder = data_dir / split / name
            if not folder.is_dir():
                continue
            for path in _image_files(folder):
                try:
                    with Image.open(path) as img:
                        img.verify()
                except Exception:
                    bad.append(str(path))
    return bad


def check_patient_leakage(data_dir: Path) -> dict:
    """Find patient IDs (from filenames) that appear in more than one split."""
    patients = defaultdict(set)      # patient id -> set of splits
    unparsed = 0
    total = 0
    for split in config.SPLITS:
        for name in config.CLASS_NAMES:
            folder = data_dir / split / name
            if not folder.is_dir():
                continue
            for path in _image_files(folder):
                total += 1
                match = PATIENT_PATTERN.match(path.name)
                if match:
                    patients[match.group(2)].add(split)
                else:
                    unparsed += 1
    result = {"images_checked": total, "unparsed_filenames": unparsed,
              "verifiable": total > 0 and unparsed < total * 0.5}
    if not result["verifiable"]:
        result["message"] = ("Most filenames do not follow DISEASE-patientID-number, so "
                             "patient-level separation CANNOT be verified.")
        return result
    shared = {pid: sorted(s) for pid, s in patients.items() if len(s) > 1}
    result["patients_total"] = len(patients)
    result["patients_in_multiple_splits"] = len(shared)
    result["examples"] = dict(list(shared.items())[:10])
    result["message"] = ("No patient appears in more than one split."
                         if not shared else
                         f"{len(shared)} patient IDs appear in more than one split: "
                         "test accuracy may be optimistic (data leakage).")
    return result


def check_duplicates(data_dir: Path) -> dict:
    """Find byte-identical files that appear in different splits (MD5 hash)."""
    seen = {}
    cross = []
    for split in config.SPLITS:
        for name in config.CLASS_NAMES:
            folder = data_dir / split / name
            if not folder.is_dir():
                continue
            for path in _image_files(folder):
                digest = hashlib.md5(path.read_bytes()).hexdigest()
                if digest in seen and seen[digest][0] != split:
                    cross.append((str(path), seen[digest][1]))
                else:
                    seen.setdefault(digest, (split, str(path)))
    return {"cross_split_duplicates": len(cross), "examples": cross[:10]}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Validate the OCT dataset folder.")
    parser.add_argument("--data-dir", type=Path, default=config.DATASET_DIR)
    parser.add_argument("--results-dir", type=Path, default=config.RESULTS_DIR)
    parser.add_argument("--check-images", action="store_true",
                        help="open every image to find corrupt files (slow)")
    parser.add_argument("--check-duplicates", action="store_true",
                        help="hash every file to find exact duplicates across splits (slow)")
    args = parser.parse_args(argv)

    report = check_structure(args.data_dir)
    print(f"\nDataset folder: {args.data_dir}")
    for split, counts in report["counts"].items():
        print(f"  {split:<5} " + "  ".join(f"{k}={v}" for k, v in counts.items())
              + f"   (total {sum(counts.values())})")

    if not report["errors"]:
        report["patient_leakage"] = check_patient_leakage(args.data_dir)
        print("\nPatient-level check:", report["patient_leakage"]["message"])
        if args.check_images:
            print("Opening every image (this can take a while)...")
            report["unreadable_images"] = check_unreadable(args.data_dir)
            print(f"Unreadable images: {len(report['unreadable_images'])}")
        if args.check_duplicates:
            print("Hashing files (this can take a while)...")
            report["duplicates"] = check_duplicates(args.data_dir)
            print(f"Identical files across splits: {report['duplicates']['cross_split_duplicates']}")

    for warning in report["warnings"]:
        print("WARNING:", warning)
    for error in report["errors"]:
        print("ERROR:", error)

    save_json(report, args.results_dir / "dataset_report.json")
    if report["errors"]:
        print("\nDataset check FAILED. See docs in README.md (Dataset setup).")
        return 1
    print("\nDataset structure check passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
