"""
download_sed.py — pull just the sedation-rest EEG files we need from OpenNeuro
ds005620, without downloading the full 77 GB dataset.

Uses boto3 with anonymous (unsigned) access to the public OpenNeuro S3 bucket,
so there's no AWS account, no AWS CLI, and no PATH headaches — it runs the same
way explore.py does.

Usage:
    python src/download_sed.py            # dry run: list what WOULD download
    python src/download_sed.py --go       # actually download
"""

import sys
from pathlib import Path

import boto3
from botocore import UNSIGNED
from botocore.config import Config

BUCKET = "openneuro.org"
DATASET = "ds005620"
DEST = Path("data") / DATASET

# which subjects and which condition to grab
SUBJECTS = ["sub-1010", "sub-1016"]
# a file is kept only if this string appears in its name
CONDITION_MATCH = "task-sed_acq-rest"
# top-level metadata worth having
EXTRA_KEYS = [
    f"{DATASET}/dataset_description.json",
    f"{DATASET}/participants.tsv",
    f"{DATASET}/participants.json",
]


def main():
    go = "--go" in sys.argv

    s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED))

    keys_to_get = []

    # 1) find the condition files for each subject
    for sub in SUBJECTS:
        prefix = f"{DATASET}/{sub}/eeg/"
        paginator = s3.get_paginator("list_objects_v2")
        found_any = False
        for page in paginator.paginate(Bucket=BUCKET, Prefix=prefix):
            for obj in page.get("Contents", []):
                key = obj["Key"]
                if CONDITION_MATCH in key:
                    keys_to_get.append((key, obj["Size"]))
                    found_any = True
        if not found_any:
            print(f"  ! No '{CONDITION_MATCH}' files found under {prefix}")

    # 2) add metadata files (look up their size)
    for key in EXTRA_KEYS:
        try:
            head = s3.head_object(Bucket=BUCKET, Key=key)
            keys_to_get.append((key, head["ContentLength"]))
        except Exception:
            print(f"  ! Metadata not found: {key}")

    if not keys_to_get:
        sys.exit("Nothing matched. Check the subject IDs in SUBJECTS.")

    total = sum(size for _, size in keys_to_get)
    print(f"\n{'DOWNLOADING' if go else 'DRY RUN -- would download'} "
          f"{len(keys_to_get)} files, {total / 1e6:.1f} MB total:\n")
    for key, size in keys_to_get:
        print(f"  {size/1e6:8.1f} MB  {key}")

    if not go:
        print("\nLooks right? Re-run with --go to download:")
        print("    python src/download_sed.py --go")
        return

    # 3) download, preserving the BIDS folder structure under data/ds005620/
    print()
    for key, size in keys_to_get:
        # strip the leading "ds005620/" so it nests cleanly under DEST
        rel = key[len(DATASET) + 1:]
        out = DEST / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        print(f"  -> {out}")
        s3.download_file(BUCKET, key, str(out))
    print(f"\nDone. Files are under {DEST.resolve()}")


if __name__ == "__main__":
    main()