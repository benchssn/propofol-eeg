"""
topomap.py — Step 3b: spatial diagnosis of the sedation band-power changes.

Plots the awake -> sedation change in relative band power as scalp topographic
maps (sed minus awake) for delta, alpha, and beta.

Purpose: decide whether the beta increase under sedation is NEURAL or MUSCLE.
    - frontal/central beta increase  -> neural ("propofol beta buzz")
    - edge/temporal beta increase    -> muscle (EMG) contamination

Usage:
    python src/topomap.py            # defaults to sub-1010
    python src/topomap.py sub-1010
"""

import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne

DERIV_DIR = Path("data") / "derivatives"
FIG_DIR = Path("results") / "figures"

BANDS_TO_MAP = {
    "delta": (1, 4),
    "alpha": (8, 13),
    "beta": (13, 30),
}


def load_condition(subject: str, match: str):
    files = sorted(DERIV_DIR.glob(f"{subject}_*{match}*-epo.fif"))
    if not files:
        return None
    parts = [mne.read_epochs(f, preload=True, verbose="ERROR") for f in files]
    epochs = mne.concatenate_epochs(parts) if len(parts) > 1 else parts[0]
    epochs.pick("eeg")  # drop eog/emg so they don't appear on the scalp map
    print(f"  {match:5s}: {len(epochs)} epochs from {len(files)} file(s)")
    return epochs


def per_channel_relative_power(epochs):
    """Return (info, dict band -> array of relative power per channel),
    averaged over epochs. Relative = band power / total 1-45 Hz power."""
    psd = epochs.compute_psd(method="welch", fmin=1, fmax=45, verbose="ERROR")
    psds, freqs = psd.get_data(return_freqs=True)  # (n_epochs, n_chan, n_freqs)

    total = psds.sum(axis=-1, keepdims=True)
    rel = psds / total

    out = {}
    for band, (lo, hi) in BANDS_TO_MAP.items():
        idx = (freqs >= lo) & (freqs < hi)
        # sum over band bins -> (n_epochs, n_chan), then mean over epochs
        out[band] = rel[:, :, idx].sum(axis=-1).mean(axis=0)
    return epochs.info, out


def main():
    subject = sys.argv[1] if len(sys.argv) > 1 else "sub-1010"
    print(f"\n=== Step 3b: topographic diagnosis, {subject} ===")

    awake = load_condition(subject, "awake")
    sed = load_condition(subject, "sed")
    if awake is None or sed is None:
        raise SystemExit(f"Need both awake and sed epochs for {subject}.")

    info, awake_bp = per_channel_relative_power(awake)
    _, sed_bp = per_channel_relative_power(sed)

    # awake -> sed change, per channel, per band
    diffs = {b: sed_bp[b] - awake_bp[b] for b in BANDS_TO_MAP}

    # symmetric colour scale per band so warm/cool is honest
    fig, axes = plt.subplots(1, len(BANDS_TO_MAP), figsize=(13, 4.2))
    for ax, (band, diff) in zip(axes, diffs.items()):
        vmax = np.abs(diff).max()
        im, _ = mne.viz.plot_topomap(
            diff, info, axes=ax, show=False, cmap="RdBu_r",
            vlim=(-vmax, vmax), contours=4,
        )
        ax.set_title(f"{band}\n(sed − awake)", fontsize=11)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(
        f"{subject}: change in relative band power under sedation\n"
        "red = more under sedation, blue = less",
        fontsize=12,
    )
    fig.tight_layout()

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / f"{subject}_topomap_sed_minus_awake.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)

    # numeric sanity check: frontal vs lateral beta change
    beta = diffs["beta"]
    chs = np.array(awake.ch_names)
    frontal = [c for c in ["Fz", "FCz", "Fpz", "AFz", "F1", "F2"] if c in chs]
    lateral = [c for c in ["T7", "T8", "FT7", "FT8", "TP7", "TP8"] if c in chs]

    def mean_for(names):
        idx = [list(chs).index(c) for c in names]
        return beta[idx].mean()

    print("\nBeta change (sed − awake):")
    if frontal:
        print(f"  frontal/central ({frontal}): {mean_for(frontal):+.3f}")
    if lateral:
        print(f"  lateral/temporal ({lateral}): {mean_for(lateral):+.3f}")
    print(
        "\nInterpretation:\n"
        "  beta increase strongest FRONTAL/CENTRAL  -> neural 'beta buzz' (real)\n"
        "  beta increase strongest LATERAL/TEMPORAL -> muscle (EMG) artifact\n"
        f"\nSaved figure -> {out.resolve()}"
    )


if __name__ == "__main__":
    main()