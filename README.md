# Propofol Sedation EEG: a reproducible band-power analysis

A small, fully reproducible EEG analysis pipeline that tests how resting-state
spectral power changes between **wakefulness** and **propofol sedation**, using
the open dataset [OpenNeuro ds005620](https://openneuro.org/datasets/ds005620)
(Bajwa et al., *A repeated awakening study exploring the capacity of complexity
measures to capture dreaming during propofol sedation*).

Every figure in this repository is regenerated from the raw recordings by a
single command. The emphasis is on a defensible, transparent method rather than
a complex one.

---

## The question

Propofol changes the EEG in characteristic ways. The textbook *deep-anaesthesia*
signature is increased slow (delta) power and "alpha anteriorization" — a frontal
alpha rhythm with loss of posterior alpha. This dataset, however, uses a
**light, rousable sedation** (subjects are repeatedly woken to report on
experience), so the predictions worth testing here are:

1. Does relative band power shift between awake (eyes-closed rest) and sedation?
2. Is any change **neural** or an artifact of **muscle** activity (which is
   stronger and messier under sedation)?

The hypothesis is stated *before* looking at results, and the analysis reports
what it found whether or not it matched.

---

## Reproduce it

```bash
# 1. environment
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. get just the files needed (not the full 77 GB dataset)
python src/download_sed.py --go        # sedation files for the example subjects
# awake recording(s) go under data/ (see "Data" below)

# 3. run the whole analysis -> every figure regenerates into results/figures/
python run_analysis.py
```

`run_analysis.py` runs preprocessing, feature extraction, and the topographic
diagnosis in order. Pass a subject id (`python run_analysis.py sub-1016`) to
target a different participant, or `--skip-preprocess` to reuse cached epochs.

---

## Pipeline

| Step | Script | Input → Output | What it does |
|------|--------|----------------|--------------|
| 1 | `src/explore.py` | `.vhdr` → PSD plot | Sanity check: confirm the data loads and looks like EEG before building anything |
| — | `src/download_sed.py` | OpenNeuro S3 → `data/` | Pulls **only** the needed conditions (a few hundred MB) instead of the full 77 GB |
| 2 | `src/preprocess.py` | raw `.vhdr` → `-epo.fif` | Identical cleaning of every recording (see below) |
| 3 | `src/features.py` | epochs → bar chart + stats | Relative band power, awake vs sed, per band |
| 3b | `src/topomap.py` | epochs → scalp maps | Where on the scalp the changes sit (neural vs muscle) |

### Preprocessing choices (and why)

Both conditions pass through the **same function**, so the comparison is fair:

- **Aux channels relabelled** — `VEOG`/`HEOG`→`eog`, `EMG`→`emg`, so eye and
  muscle channels are excluded from EEG averages.
- **Standard 10-05 montage** set, enabling region-based and topographic analysis.
- **Band-pass 1–45 Hz**, which also removes the 50 Hz mains line (Norwegian data).
- **Downsampled 5000 → 250 Hz.** Only ≤45 Hz is analysed, so this is lossless for
  the question and makes the pipeline ~20× faster and smaller.
- **Average reference**, the standard for resting band-power work.
- **2 s fixed-length epochs**, with peak-to-peak rejection at 150 µV to drop gross
  artifact. Rejection rates are logged per recording (sedation runs are noisier —
  one transition run lost ~47% of epochs, which is itself informative).

### Why relative power

Each band is expressed as a fraction of total 1–45 Hz power, not as absolute
amplitude. Absolute EEG amplitude drifts with impedance, reference and anatomy;
relative power asks *where in the spectrum the energy is concentrated*, which is
what the hypothesis is actually about.

---

## Findings (subject sub-1010, within-subject)

This is a **within-subject case study** (one participant's awake recording vs
their three pooled sedation runs) — the cleanest possible contrast, since
electrodes and anatomy are held constant and only the drug state changes.

**1. Frontal beta augmentation ("beta buzz").**
Relative beta power rose sharply under sedation (0.11 → 0.36). The topographic map
shows this increase is **frontal/central-dominant** (frontal change +0.31 vs
lateral/temporal +0.25), consistent with the known beta-augmentation signature of
*sedative-dose* propofol — distinct from the deep-anaesthesia picture.

**2. Alpha anteriorization, revealed spatially.**
The whole-head alpha average barely moved, so a scalar test missed it. The
topographic map, however, shows **posterior/occipital alpha decreasing** with a
relative **frontal** shift — classic propofol alpha anteriorization. This is the
clearest demonstration in the project of why spatial analysis matters: a
channel-averaged number cancelled out an effect that is real and localised.

**3. No delta surge.**
Relative delta *decreased* globally rather than increasing. This is consistent
with light, rousable sedation (the delta surge is a deeper-anaesthesia feature),
not a contradiction of the literature — it tells you which point on the
sedation–anaesthesia continuum this dataset captures.

**4. Muscle confound: identified and partially ruled out.**
Because muscle activity sits in the beta/gamma range and sedation recordings are
noisier, the beta increase was explicitly checked for muscle contamination via
its topography. The frontal dominance argues for a genuine neural component, but
beta is elevated broadly enough that some muscle is likely riding on top. ICA-based
cleaning is the natural next step before treating the beta magnitude as exact.

---

## Honest limitations

- **n = 1.** This is a within-subject case study, not a group result. The pooled
  per-epoch statistics produce tiny p-values purely because there are hundreds of
  epochs — so the **direction and effect size** are the real findings, not the
  significance stars. Subject-level statistics require more participants.
- **Two subjects downloaded** so far; the pipeline is built to scale to all 21 by
  extending the subject list in `download_sed.py`.
- **Muscle not fully removed.** ICA cleaning is planned, not yet applied.

---

## Repository layout

```
.
├── README.md
├── requirements.txt
├── run_analysis.py          # one-command reproduction
├── src/
│   ├── explore.py           # Step 1  sanity check
│   ├── download_sed.py      # selective OpenNeuro download
│   ├── preprocess.py        # Step 2  cleaning + epoching
│   ├── features.py          # Step 3  band power + stats
│   └── topomap.py           # Step 3b spatial diagnosis
├── data/                    # raw + derivatives (gitignored)
└── results/figures/         # generated figures (committed)
```

## Data & licence

Data: [OpenNeuro ds005620](https://openneuro.org/datasets/ds005620), released
under CC0. Please cite the original authors (Bajwa et al., 2024) if you use it.
This analysis code is provided for portfolio/educational purposes.