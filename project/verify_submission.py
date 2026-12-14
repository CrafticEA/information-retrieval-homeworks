"""Check the Kaggle CSV and compare candidate scores with submission #3."""
import argparse
import csv
import hashlib
import math
from pathlib import Path

REFERENCE = Path(__file__).with_name("submission_reference.csv")
REFERENCE_SHA256 = "82e4e4cd74ffdc2344029153801cf599a58e6f9e5a6269a8dd309832fd8367cd"


def object_ids(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return [row["ObjectId"] for row in csv.DictReader(file)]


def check_format(path, expected):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file)
        if next(reader, None) != ["ObjectId", "Score"]:
            raise ValueError("Expected header ObjectId,Score")
        actual = []
        for line, row in enumerate(reader, 2):
            try:
                valid = len(row) == 2 and math.isfinite(float(row[1]))
            except ValueError:
                valid = False
            if not valid:
                raise ValueError(f"Invalid candidate score on line {line}")
            actual.append(row[0])
    if actual != expected:
        raise ValueError("ObjectId values or row order differ from objects.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("submission", type=Path, nargs="?", default=REFERENCE)
    args = parser.parse_args()
    try:
        expected = object_ids(args.data / "objects.csv")
        sample = object_ids(args.data / "sample_submission.csv")
        if not expected or len(expected) != len(set(expected)) or sorted(expected) != sorted(sample):
            raise ValueError("Inconsistent ObjectId values in competition input files")
        check_format(args.submission, expected)
        actual = args.submission.read_bytes()
        print(f"Verified {len(expected):,} rows. SHA-256: {hashlib.sha256(actual).hexdigest()}")
        reference = REFERENCE.read_bytes()
        if hashlib.sha256(reference).hexdigest() != REFERENCE_SHA256:
            raise ValueError(f"Reference CSV has an unexpected SHA-256: {REFERENCE.name}")
        if actual != reference:
            raise ValueError(f"CSV differs from the reference submission: {REFERENCE.name}")
    except (OSError, KeyError, ValueError, csv.Error) as error:
        parser.exit(1, f"{error}\n")
    print(f"Byte-for-byte match: {REFERENCE.name}")


if __name__ == "__main__":
    main()
