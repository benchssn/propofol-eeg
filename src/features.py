"""
features.py — Step 3 of the propofol-sedation EEG pipeline.

Loads one subject's preprocessed epochs (awake vs sedation), computes RELATIVE
band power per epoch, and tests the propofol hypothesis:
    sedation -> MORE delta power, LESS (posterior) alpha power.

Relative power (each band as a fraction of total 1-45 Hz power) is used rather
than absolute power so the two recordings are comparable despite differences in
overall amplitude (impedance, reference, etc.).

Produces a side-by-side bar plot with error bars and prints a simple stats
summary to the console.

Usage:
    python src/features.py            # defaults to sub-1010
    python src/features.py sub-1010
"""

import sys
from pathlib import Path

import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne

DERIV_DIR = Path("data") / "derivatives"
FIG_DIR = Path("results") / "figures"

# band definitions (Hz)
BANDS = {
    "delta": (1, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta": (13, 30),
    "gamma": (30, 45),
}

# posterior channels — where awake eyes-closed alpha lives, and where propofol
# is expected to suppress it most clearly
POSTERIOR = ["O1", "Oz", "O2", "PO3", "POz", "PO4", "PO7", "PO8", "P1", "Pz", "P2"]


def load_condition(subject: str, match: str):
    """Load and concatenate all epoch files for a subject matching `match`
    (e.g. 'awake' or 'sed'). Returns a single Epochs object or None."""
    files = sorted(DERIV_DIR.glob(f"{subject}_*{match}*-epo.fif"))
    if not files:
        return None
    parts = [mne.read_epochs(f, preload=True, verbose="ERROR") for f in files]
    epochs = mne.concatenate_epochs(parts) if len(parts) > 1 else parts[0]
    print(f"  {match:5s}: {len(epochs)} epochs from {len(files)} file(s)")
    return epochs


def relative_band_power(epochs, picks=None):
    """Return dict band -> array of per-epoch relative power, averaged over the
    chosen channels."""
    psd = epochs.compute_psd(
        method="welch", fmin=1, fmax=45, picks=picks or "eeg", verbose="ERROR"
    )
    psds, freqs = psd.get_data(return_freqs=True)  # (n_epochs, n_chan, n_freqs)

    # total power per epoch/channel across the analysed range, for normalisation
    total = psds.sum(axis=-1, keepdims=True)
    rel = psds / total  # relative power

    out = {}
    for band, (lo, hi) in BANDS.items():
        idx = (freqs >= lo) & (freqs < hi)
        # sum band bins, then average across channels -> one value per epoch
        out[band] = rel[:, :, idx].sum(axis=-1).mean(axis=1)
    return out


def summarise(name, awake_vals, sed_vals):
    """Print mean±sd and a Mann-Whitney test (non-parametric: epoch
    distributions aren't guaranteed normal)."""
    a_m, a_s = np.mean(awake_vals), np.std(awake_vals)
    s_m, s_s = np.mean(sed_vals), np.std(sed_vals)
    u, p = stats.mannwhitneyu(awake_vals, sed_vals, alternative="two-sided")
    arrow = "↑" if s_m > a_m else "↓"
    print(f"  {name:18s} awake {a_m:.3f}±{a_s:.3f} | "
          f"sed {s_m:.3f}±{s_s:.3f}  (sed {arrow})  p={p:.2e}")
    return a_m, a_s, s_m, s_s, p


def main():
    subject = sys.argv[1] if len(sys.argv) > 1 else "sub-1010"
    print(f"\n=== Step 3: band power, {subject} (within-subject) ===")

    awake = load_condition(subject, "awake")
    sed = load_condition(subject, "sed")
    if awake is None or sed is None:
        raise SystemExit(
            f"Need both an awake and a sed file for {subject} in {DERIV_DIR}."
        )

    # which posterior channels actually exist in this recording
    post = [ch for ch in POSTERIOR if ch in awake.ch_names]

    # --- whole-head relative band power ---
    awake_bp = relative_band_power(awake)
    sed_bp = relative_band_power(sed)

    print("\nWhole-head relative band power (Mann-Whitney U):")
    stats_rows = {}
    for band in BANDS:
        stats_rows[band] = summarise(band, awake_bp[band], sed_bp[band])

    # --- posterior alpha specifically (the strongest propofol prediction) ---
    awake_post = relative_band_power(awake, picks=post)
    sed_post = relative_band_power(sed, picks=post)
    print(f"\nPosterior alpha only (channels: {post}):")
    summarise("posterior alpha", awake_post["alpha"], sed_post["alpha"])

    # --- hypothesis check, stated plainly ---
    print("\nHypothesis check (propofol prediction):")
    d = stats_rows["delta"]
    a = stats_rows["alpha"]
    print(f"  delta UP in sedation?  {'YES' if d[2] > d[0] else 'no':<3}  "
          f"(awake {d[0]:.3f} -> sed {d[2]:.3f})")
    print(f"  alpha DOWN in sedation? {'YES' if a[2] < a[0] else 'no':<3}  "
          f"(awake {a[0]:.3f} -> sed {a[2]:.3f})")

    # --- figure: grouped bars, awake vs sed, per band ---
    bands = list(BANDS.keys())
    awake_means = [stats_rows[b][0] for b in bands]
    awake_sds = [stats_rows[b][1] for b in bands]
    sed_means = [stats_rows[b][2] for b in bands]
    sed_sds = [stats_rows[b][3] for b in bands]

    x = np.arange(len(bands))
    w = 0.38
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - w/2, awake_means, w, yerr=awake_sds, capsize=4,
           label="awake (EC)", color="#4878a8")
    ax.bar(x + w/2, sed_means, w, yerr=sed_sds, capsize=4,
           label="sedation (rest)", color="#d9622b")

    # significance stars from the whole-head tests
    for i, b in enumerate(bands):
        p = stats_rows[b][4]
        star = "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < 5e-2 else "ns"
        top = max(awake_means[i] + awake_sds[i], sed_means[i] + sed_sds[i])
        ax.text(i, top + 0.01, star, ha="center", va="bottom", fontsize=11)

    ax.set_xticks(x)
    ax.set_xticklabels([b.capitalize() for b in bands])
    ax.set_ylabel("Relative power (fraction of 1–45 Hz total)")
    ax.set_title(f"{subject}: relative band power, awake vs propofol sedation")
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / f"{subject}_bandpower_awake_vs_sed.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved figure -> {out.resolve()}")
    print("  Stars: *** p<.001  ** p<.01  * p<.05  ns = not significant")


if __name__ == "__main__":
    main()