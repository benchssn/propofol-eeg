"""
run_analysis.py — regenerate the entire analysis from preprocessed data to
final figures with a single command.

This is the reproducibility entry point: given the raw BrainVision recordings
under data/, it runs every step in order and writes all results to
results/figures/.

    Step 2  preprocess.py   raw .vhdr  -> cleaned, epoched -epo.fif
    Step 3  features.py     epochs     -> band-power bar chart + stats
    Step 3b topomap.py      epochs     -> scalp topographies (spatial diagnosis)

Usage:
    python run_analysis.py                 # default subject (sub-1010)
    python run_analysis.py sub-1016        # a different subject
    python run_analysis.py --skip-preprocess   # reuse existing -epo.fif files
"""

import subprocess
import sys
from pathlib import Path

SRC = Path("src")


def run(script: str, *args: str):
    cmd = [sys.executable, str(SRC / script), *args]
    print(f"\n{'='*70}\n RUN: {' '.join(cmd)}\n{'='*70}")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        sys.exit(f"\nStep failed: {script} (exit code {result.returncode})")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    subject = args[0] if args else "sub-1010"
    skip_pre = "--skip-preprocess" in sys.argv

    print(f"Reproducible run for: {subject}")

    if not skip_pre:
        run("preprocess.py")            # processes every .vhdr under data/
    else:
        print("\n(skipping preprocessing — reusing existing -epo.fif files)")

    run("features.py", subject)         # band-power bar chart + console stats
    run("topomap.py", subject)          # scalp topographies

    figs = sorted(Path("results/figures").glob(f"{subject}_*.png"))
    print(f"\n{'='*70}\n DONE. Figures for {subject}:")
    for f in figs:
        print(f"   {f}")
    print("="*70)


if __name__ == "__main__":
    main()