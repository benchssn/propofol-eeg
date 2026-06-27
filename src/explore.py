"""
explore.py — Step 1 sanity check for the propofol-sedation EEG pipeline.

Loads a single BrainVision recording, prints what's inside, and saves a
power-spectral-density plot so we can confirm the data looks like real EEG
before building anything downstream.

Usage:
    python src/explore.py /path/to/sub-1016_task-awake_acq-EC_eeg.vhdr
    # or, with no argument, it finds the first .vhdr under DATA_DIR
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save figures to disk instead of opening a window
import matplotlib.pyplot as plt
import mne

# --- edit if you'd rather not pass a path on the command line ---
DATA_DIR = Path("data")
FIG_DIR = Path("results/figures")


def find_first_vhdr(root: Path):
    matches = sorted(root.rglob("*.vhdr"))
    return matches[0] if matches else None


def main():
    if len(sys.argv) > 1:
        vhdr = Path(sys.argv[1])
    else:
        vhdr = find_first_vhdr(DATA_DIR)
        if vhdr is None:
            sys.exit(
                f"No .vhdr passed and none found under {DATA_DIR.resolve()}.\n"
                f"Run: python src/explore.py /path/to/file.vhdr"
            )

    print(f"Loading: {vhdr}")
    raw = mne.io.read_raw_brainvision(vhdr, preload=True, verbose="ERROR")

    print("\n=== Recording summary ===")
    print(f"Sampling rate : {raw.info['sfreq']:.1f} Hz")
    print(f"Duration      : {raw.times[-1]:.1f} s")
    print(f"N channels    : {len(raw.ch_names)}")
    print(f"Channel names : {raw.ch_names}")

    types = raw.get_channel_types()
    print(f"Channel types : {dict((t, types.count(t)) for t in set(types))}")

    print("\n=== Annotations / events ===")
    if len(raw.annotations):
        kinds = sorted(set(raw.annotations.description))
        print(f"{len(raw.annotations)} annotations, kinds: {kinds}")
    else:
        print("No annotations found.")

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig = raw.compute_psd(fmax=45).plot(show=False)
    out = FIG_DIR / f"{vhdr.stem}_psd.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved PSD plot -> {out.resolve()}")
    print(
        "\nOpen that PNG. You want 1/f falloff and ideally an alpha bump (~10 Hz). "
        "A spike at 50 Hz is mains noise — expected, we'll filter it in Step 2."
    )


if __name__ == "__main__":
    main()