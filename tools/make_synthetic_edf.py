"""
Generate SYNTHETIC multichannel 'EEG' EDF files for testing the pipeline.

!!  These are NOT real EEG.  Results on them mean nothing about epilepsy.  !!
They exist only so the code can be exercised end-to-end (file discovery, EDF
reading, preprocessing, feature extraction, detectors, cross-validation) and so
the statistical machinery can be checked against known ground truth.

Generative model (very simple):
  * background  : independent 1/f noise per channel
  * 'alpha'     : ~10 Hz rhythm, strong in posterior channels, mixed spatially
  * 'theta'     : ~5.5 Hz rhythm; stronger and more spatially widespread in the
                  'epileptic' class (mimics interictal slowing + hypersynchrony)
  * spikes      : sparse transient discharges in the 'epileptic' class
  * subject variability: random per-channel gains, random mixing, random freq.
`--effect` scales the class difference (0 => classes identical => AUC ~ 0.5).
Requires: pip install pyedflib
"""
import argparse
from pathlib import Path
import numpy as np
import pyedflib

CH = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T3", "C3", "Cz", "C4", "T4",
      "T5", "P3", "Pz", "P4", "T6", "O1", "O2"]
# rough 2-D scalp coordinates (x: left->right, y: back->front)
XY = np.array([[-.3, 1], [.3, 1], [-.9, .6], [-.4, .6], [0, .6], [.4, .6], [.9, .6],
               [-1, 0], [-.5, 0], [0, 0], [.5, 0], [1, 0],
               [-.9, -.6], [-.4, -.6], [0, -.6], [.4, -.6], [.9, -.6], [-.3, -1], [.3, -1]])


def one_over_f(n, rng):
    f = np.fft.rfftfreq(n)
    f[0] = f[1]
    spec = (rng.standard_normal(f.size) + 1j * rng.standard_normal(f.size)) / f
    x = np.fft.irfft(spec, n)
    return x / x.std()


def make_subject(label, fs, dur, effect, rng):
    n = int(fs * dur)
    t = np.arange(n) / fs
    C = len(CH)
    gains = np.exp(rng.normal(0, 0.35, C))                    # electrode gain variability
    bg = np.stack([one_over_f(n, rng) for _ in range(C)])
    # spatial footprints
    d = np.linalg.norm(XY[:, None] - XY[None], axis=2)
    def source(center, width):
        w = np.exp(-(np.linalg.norm(XY - center, axis=1) / width) ** 2)
        return w / w.max()
    f_alpha = rng.uniform(9, 11)
    alpha = np.sin(2 * np.pi * f_alpha * t + rng.uniform(0, 6.28)) * (1 + 0.5 * one_over_f(n, rng) * 0.3)
    a_foot = source(np.array([0, -0.9]), 0.8) * rng.uniform(0.8, 1.2)
    f_theta = rng.uniform(5, 6.5)
    theta = np.sin(2 * np.pi * f_theta * t + rng.uniform(0, 6.28)) * (1 + 0.3 * one_over_f(n, rng))
    if label == 1:
        th_foot = source(rng.uniform(-.5, .5, 2), 1.4) * (0.5 * effect * rng.uniform(0.7, 1.3))
        alpha_amp = 1.6 - 0.6 * effect
    else:
        th_foot = source(rng.uniform(-.5, .5, 2), 0.8) * (0.15 * rng.uniform(0.5, 1.5))
        alpha_amp = 1.6
    X = bg * 1.0 + alpha_amp * a_foot[:, None] * alpha[None] + th_foot[:, None] * theta[None] * 1.6
    if label == 1 and effect > 0:                               # sparse interictal spikes
        for _ in range(int(dur / 20 * effect * rng.uniform(0.5, 1.5))):
            k = rng.integers(fs, n - fs)
            foot = source(rng.uniform(-1, 1, 2), 0.7)
            w = np.exp(-((np.arange(-20, 20)) / 6.0) ** 2) * np.sign(rng.standard_normal())
            X[:, k - 20:k + 20] += 6 * effect * foot[:, None] * w[None]
    return (X * gains[:, None] * 12.0)                          # ~ tens of microvolts


def write_edf(path, X, fs, names, patient):
    C, n = X.shape
    w = pyedflib.EdfWriter(str(path), C, file_type=pyedflib.FILETYPE_EDFPLUS)
    w.setPatientCode(patient)
    hdr = []
    for i in range(C):
        hdr.append(dict(label=f"EEG {names[i]}-REF", dimension="uV", sample_frequency=fs,
                        physical_min=-3200, physical_max=3200, digital_min=-32768, digital_max=32767,
                        transducer="", prefilter=""))
    w.setSignalHeaders(hdr)
    w.writeSamples([np.ascontiguousarray(X[i]) for i in range(C)])
    w.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="synthetic_data")
    ap.add_argument("--n_per_class", type=int, default=12)
    ap.add_argument("--dur", type=float, default=240.0)
    ap.add_argument("--fs", type=int, default=256)
    ap.add_argument("--effect", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    for lab, name in [(0, "healthy"), (1, "epileptic")]:
        (out / name).mkdir(parents=True, exist_ok=True)
        for i in range(a.n_per_class):
            X = make_subject(lab, a.fs, a.dur, a.effect, rng)
            write_edf(out / name / f"{name[:3]}_{i:02d}.edf", X, a.fs, CH, f"{name}{i:02d}")
    print("wrote", a.n_per_class * 2, "EDF files to", out)
