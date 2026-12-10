"""
Preprocessing: channel harmonisation, resampling, band filtering, windowing,
artifact rejection.  Everything here is classical signal processing -- no
learning involved.
"""
import re
from dataclasses import dataclass, field
from fractions import Fraction
import numpy as np
from scipy import signal

from edf_reader import read_edf

BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30),
         "gamma": (30, 45), "broad": (1, 45)}

STANDARD_19 = ["FP1", "FP2", "F7", "F3", "FZ", "F4", "F8", "T7", "C3", "CZ", "C4", "T8",
               "P7", "P3", "PZ", "P4", "P8", "O1", "O2"]
_ALIAS = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
_NON_EEG = re.compile(r"^(ECG|EKG|EOG|EMG|RESP|PHOTIC|TRIG|STI|DC\d|ANNOT|IBI|BURSTS|SUPPR|PULSE|SPO2|"
                      r"LOC|ROC|SAO2|FLOW|THOR|ABDO|EVENT|MARK|STATUS|X\d|OSAT|PR$|HR$)", re.I)


def canon(label: str) -> str:
    s = label.upper().strip()
    s = re.sub(r"^EEG[\s_\-:]*", "", s)
    s = re.sub(r"[\s\._]", "", s)
    s = re.sub(r"-(REF|LE|RE|AR|AV|AVG|M1|M2|A1|A2)$", "", s)
    return _ALIAS.get(s, s)


@dataclass
class PreprocConfig:
    fs_target: float = 128.0
    win_sec: float = 10.0
    step_sec: float = None            # default: non-overlapping
    reference: str = "none"           # 'none' | 'car'
    edge_sec: float = 2.0             # trimmed from both ends (filter transients)
    reject_uv: float = 500.0          # reject window if peak-to-peak (broadband) exceeds this
    flat_uv: float = 0.05             # reject window if any channel std below this
    bands: tuple = ("delta", "theta", "alpha", "beta", "gamma", "broad")
    channels: tuple = None            # explicit canonical channel list, or None = auto
    max_win_per_subject: int = None   # optional cap (random subsample, seeded)
    seed: int = 0


def common_channels(paths, explicit=None):
    """Canonical channel list shared by every file (header-only pass)."""
    sets, fs_maps = [], []
    for p in paths:
        f = read_edf(p, labels_only=True)
        fmap = {}
        for s in f.signals:
            c = canon(s.label)
            if not _NON_EEG.match(c):
                fmap.setdefault(c, s.fs)
        sets.append(set(fmap))
        fs_maps.append(fmap)
    inter = set.intersection(*sets)
    if explicit:
        explicit = [canon(c) for c in explicit]
        miss = [c for c in explicit if c not in inter]
        if miss:
            raise ValueError(f"requested channels not present in every file: {miss}")
        chans = list(explicit)
    elif all(c in inter for c in STANDARD_19):
        chans = list(STANDARD_19)
    else:
        chans = sorted(inter)
        if len(chans) < 4:
            raise ValueError(f"Only {len(chans)} channels are common to all files: {chans}")
    min_fs = min(fm[c] for fm in fs_maps for c in chans)
    return chans, min_fs


def load_recording(path, channels, fs_target):
    f = read_edf(path)
    by_name = {}
    for s in f.signals:
        by_name.setdefault(canon(s.label), s)      # first occurrence wins
    X, fs = [], None
    for c in channels:
        s = by_name[c]
        x = s.data
        if abs(s.fs - fs_target) > 1e-6:
            fr = Fraction(fs_target / s.fs).limit_denominator(1000)
            x = signal.resample_poly(x, fr.numerator, fr.denominator)
        X.append(x)
    n = min(len(x) for x in X)
    return np.stack([x[:n] for x in X]), fs_target


def band_filter(X, fs, lo, hi, order=4):
    
    sos = signal.butter(order, [lo, hi], btype="band", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, X, axis=1)


def window_starts(n, fs, cfg: PreprocConfig):
    T = int(round(cfg.win_sec * fs))
    step = int(round((cfg.step_sec or cfg.win_sec) * fs))
    e = int(round(cfg.edge_sec * fs))
    starts = np.arange(e, n - e - T + 1, step)
    return starts, T
