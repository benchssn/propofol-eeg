"""
preprocess.py — Step 2 of the propofol-sedation EEG pipeline.

Finds every BrainVision (.vhdr) recording under data/, runs an IDENTICAL
cleaning pipeline on each, and saves epoched results to data/derivatives/.
Processing both conditions the same way is what makes the awake-vs-sed
comparison in Step 3 fair.

Pipeline per recording:
    load -> relabel aux channels -> set montage -> band-pass 1-45 Hz
    -> downsample to 250 Hz -> average reference -> 2 s epochs -> reject artifacts

Usage:
    python src/preprocess.py
"""

import re
from pathlib import Path

import mne

# --- config (everything tweakable lives here, for reproducibility) ---
DATA_DIR = Path("data")
DERIV_DIR = Path("data") / "derivatives"

L_FREQ, H_FREQ = 1.0, 45.0          # band-pass edges (Hz)
TARGET_SFREQ = 250.0                # downsample target (Hz)
EPOCH_SECONDS = 2.0                 # fixed-length epoch duration
REJECT_UV = 150e-6                  # drop epochs exceeding this peak-to-peak (V)

# channel-name -> type overrides (anything not EEG)
AUX_TYPES = {"VEOG": "eog", "HEOG": "eog", "EMG": "emg"}


def parse_ids(name: str):
    """Pull subject + task + acq/run out of a filename (handles the mangled
    Kaggle 'subj-' name and the clean OpenNeuro BIDS name)."""
    sub = re.search(r"sub-?j?-?(\d+)", name)
    task = re.search(r"task-([a-zA-Z0-9]+)", name)
    acq = re.search(r"acq-([a-zA-Z0-9]+)", name)
    run = re.search(r"run-(\d+)", name)
    return (
        f"sub-{sub.group(1)}" if sub else "sub-unknown",
        task.group(1) if task else "unknown",
        acq.group(1) if acq else "na",
        run.group(1) if run else None,
    )


def preprocess_one(vhdr: Path):
    sub, task, acq, run = parse_ids(vhdr.name)
    tag = f"{sub}_task-{task}_acq-{acq}" + (f"_run-{run}" if run else "")
    print(f"\n--- {tag} ---")
    print(f"    source: {vhdr.name}")

    try:
        raw = mne.io.read_raw_brainvision(vhdr, preload=True, verbose="ERROR")
    except Exception as e:
        print(f"    SKIPPED (failed to load): {e}")
        return None

    # relabel only the aux channels that are actually present
    present = {ch: t for ch, t in AUX_TYPES.items() if ch in raw.ch_names}
    if present:
        raw.set_channel_types(present)
        print(f"    relabelled aux: {present}")

    # electrode positions (eog/emg are skipped automatically)
    raw.set_montage("standard_1005", on_missing="warn", verbose="ERROR")

    # band-pass (also removes 50 Hz mains via the 45 Hz low edge)
    raw.filter(L_FREQ, H_FREQ, picks="eeg", verbose="ERROR")

    # downsample (5000 Hz -> 250 Hz)
    if raw.info["sfreq"] > TARGET_SFREQ:
        raw.resample(TARGET_SFREQ, verbose="ERROR")

    # average reference, computed from EEG channels only
    raw.set_eeg_reference("average", projection=False, verbose="ERROR")

    # fixed-length epochs (resting data has no events to lock to)
    epochs = mne.make_fixed_length_epochs(
        raw, duration=EPOCH_SECONDS, preload=True, verbose="ERROR"
    )
    n_before = len(epochs)

    # drop epochs with large artifacts (eeg channels only)
    epochs.drop_bad(reject=dict(eeg=REJECT_UV), verbose="ERROR")
    n_after = len(epochs)
    print(f"    epochs: {n_after}/{n_before} kept "
          f"({n_before - n_after} dropped as artifact)")

    if n_after == 0:
        print("    WARNING: no epochs survived — rejection may be too strict.")
        return None

    DERIV_DIR.mkdir(parents=True, exist_ok=True)
    out = DERIV_DIR / f"{tag}-epo.fif"
    epochs.save(out, overwrite=True, verbose="ERROR")
    print(f"    saved -> {out}")
    return out


def main():
    vhdrs = sorted(DATA_DIR.rglob("*.vhdr"))
    if not vhdrs:
        raise SystemExit(f"No .vhdr files found under {DATA_DIR.resolve()}")

    print(f"Found {len(vhdrs)} recording(s) to preprocess.")
    saved = [preprocess_one(v) for v in vhdrs]
    saved = [s for s in saved if s]

    print(f"\n=== Done: {len(saved)} epoch file(s) written to "
          f"{DERIV_DIR.resolve()} ===")
    # quick tally by condition so you can see the awake/sed balance
    conditions = {}
    for s in saved:
        cond = "awake" if "awake" in s.name else "sed" if "sed" in s.name else "other"
        conditions[cond] = conditions.get(cond, 0) + 1
    print(f"    by condition: {conditions}")


if __name__ == "__main__":
    main()